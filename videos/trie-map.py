import csv
import re
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


# =========================================================
# CONFIGURATION
# =========================================================
ROOT_DIR = Path(r"E:\cs2\videos")

CONFIG = {
    "base_dir": ROOT_DIR / "cut",
    "maps_dir": ROOT_DIR / "maps",

    "move_clips": False,  # True = déplacer, False = copier

    "start_sec": 5.0,
    "duration_sec": 10.0,
    "samples_per_sec": 1.0,
    "min_inliers": 10,
    "minimap_crop": (0, 0, 350, 350),

    "csv_output": ROOT_DIR / "resultats.csv",
    "debug_dir": ROOT_DIR / "debug",

    "video_extensions": (".mp4", ".avi", ".mkv", ".mov", ".webm"),
    "image_extensions": (".png", ".jpg", ".jpeg"),
}


# =========================================================
# INITIALISATION SIFT / FLANN
# =========================================================
sift = cv2.SIFT_create(nfeatures=1500)

flann = cv2.FlannBasedMatcher(
    dict(algorithm=1, trees=5),
    dict(checks=50),
)


# =========================================================
# CHARGEMENT DES IMAGES DE RÉFÉRENCE
# =========================================================
def load_map_templates(maps_dir):
    templates = {}
    maps_dir = Path(maps_dir)

    if not maps_dir.is_dir():
        print(f"ERREUR : dossier des références introuvable : {maps_dir}")
        return templates

    # Uniquement les images directement dans maps/.
    # Les sous-dossiers contenant les clips triés sont ignorés.
    for image_path in sorted(maps_dir.iterdir()):
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in CONFIG["image_extensions"]:
            continue

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            print(f"  [!] Image illisible : {image_path.name}")
            continue

        keypoints, descriptors = sift.detectAndCompute(image, None)

        if descriptors is None or len(keypoints) < 10:
            print(f"  [!] Pas assez de points : {image_path.name}")
            continue

        templates[image_path.stem] = {
            "kp": keypoints,
            "des": descriptors,
        }

        print(
            f"  [+] Référence : {image_path.stem} "
            f"({len(keypoints)} points)"
        )

    return templates


# =========================================================
# RECONNAISSANCE DE LA MINIMAP
# =========================================================
def match_minimap(frame_gray, templates):
    height, width = frame_gray.shape
    x1, y1, x2, y2 = CONFIG["minimap_crop"]

    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)

    if x2 <= x1 or y2 <= y1:
        return None, 0

    roi = frame_gray[y1:y2, x1:x2]
    keypoints, descriptors = sift.detectAndCompute(roi, None)

    if descriptors is None or len(keypoints) < 4:
        return None, 0

    best_map = None
    best_inliers = 0

    for map_name, template in templates.items():
        try:
            matches = flann.knnMatch(
                descriptors,
                template["des"],
                k=2,
            )

            # Certaines correspondances peuvent contenir moins de 2 voisins.
            good_matches = []
            for pair in matches:
                if len(pair) != 2:
                    continue

                first, second = pair
                if first.distance < 0.75 * second.distance:
                    good_matches.append(first)

            if len(good_matches) < 4:
                continue

            source_points = np.float32([
                keypoints[match.queryIdx].pt
                for match in good_matches
            ]).reshape(-1, 1, 2)

            destination_points = np.float32([
                template["kp"][match.trainIdx].pt
                for match in good_matches
            ]).reshape(-1, 1, 2)

            matrix, mask = cv2.findHomography(
                source_points,
                destination_points,
                cv2.RANSAC,
                5.0,
            )

            if matrix is None or mask is None:
                continue

            inliers = int(mask.sum())

            if inliers > best_inliers:
                best_map = map_name
                best_inliers = inliers

        except cv2.error:
            continue

    return best_map, best_inliers


# =========================================================
# ANALYSE D'UN CLIP
# =========================================================
def analyze_video(video_path, templates):
    capture = cv2.VideoCapture(str(video_path))

    try:
        if not capture.isOpened():
            raise RuntimeError("Impossible d'ouvrir la vidéo.")

        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 1 or fps > 240:
            fps = 30.0

        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        start_frame = int(CONFIG["start_sec"] * fps)

        # Si le clip est trop court, commencer au début.
        if np.isfinite(frame_count) and 0 < frame_count <= start_frame:
            start_frame = 0

        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        sample_count = max(
            1,
            int(CONFIG["duration_sec"] * CONFIG["samples_per_sec"]),
        )
        step = max(1, round(fps / CONFIG["samples_per_sec"]))

        votes = Counter()
        best_debug_by_map = {}

        for index in range(sample_count):
            if index > 0:
                for _ in range(step - 1):
                    if not capture.grab():
                        break

            success, frame = capture.read()
            if not success:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            map_name, inliers = match_minimap(gray, templates)

            if map_name is None or inliers < CONFIG["min_inliers"]:
                continue

            votes[map_name] += 1

            previous = best_debug_by_map.get(map_name)
            if previous is None or inliers > previous[1]:
                best_debug_by_map[map_name] = (frame.copy(), inliers)

        if not votes:
            return None, None

        top_map = votes.most_common(1)[0][0]
        debug_frame, inliers = best_debug_by_map[top_map]

        height, width = debug_frame.shape[:2]
        x1, y1, x2, y2 = CONFIG["minimap_crop"]

        cv2.rectangle(
            debug_frame,
            (max(0, x1), max(0, y1)),
            (min(x2, width - 1), min(y2, height - 1)),
            (0, 255, 0),
            2,
        )
        cv2.putText(
            debug_frame,
            f"{top_map} ({inliers} pts)",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        return top_map, debug_frame

    finally:
        capture.release()


# =========================================================
# RECHERCHE DES CLIPS
# =========================================================
def natural_sort_key(path):
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", path.name)
    ]


def find_clips(base_dir):
    videos = []

    for video_dir in sorted(base_dir.iterdir(), key=natural_sort_key):
        if not video_dir.is_dir():
            continue

        clips_dir = video_dir / "clips"
        if not clips_dir.is_dir():
            continue

        clips = sorted(
            (
                path for path in clips_dir.iterdir()
                if path.is_file()
                and path.suffix.lower() in CONFIG["video_extensions"]
            ),
            key=natural_sort_key,
        )

        for clip_path in clips:
            # clip_1.mp4 -> 1
            # clip_002.mp4 -> 002
            # clip_3_export.mp4 -> 3
            match = re.search(
                r"clip[_\s-]*(\d+)(?!\d)",
                clip_path.stem,
                re.IGNORECASE,
            )

            # Autres formats : prendre le numéro final.
            if match is None:
                match = re.search(r"(\d+)$", clip_path.stem)

            # Sans numéro identifiable, conserver le nom du clip.
            clip_id = match.group(1) if match else clip_path.stem

            videos.append((video_dir.name, clip_id, clip_path))

    return videos


# =========================================================
# TRAITEMENT ET RANGEMENT
# =========================================================
def main():
    base_dir = CONFIG["base_dir"]
    maps_dir = CONFIG["maps_dir"]
    debug_dir = CONFIG["debug_dir"]

    if not base_dir.is_dir():
        print(f"ERREUR : dossier des clips introuvable : {base_dir}")
        return

    if CONFIG["samples_per_sec"] <= 0 or CONFIG["duration_sec"] <= 0:
        print("ERREUR : durée et fréquence d'échantillonnage doivent être positives.")
        return

    print("=== Chargement des références ===")
    templates = load_map_templates(maps_dir)

    if not templates:
        print("Arrêt : aucune image de référence utilisable.")
        return

    print(f"\n=== Recherche dans {base_dir} ===")
    videos = find_clips(base_dir)

    if not videos:
        print("Aucun clip trouvé dans cut / NomVideo / clips.")
        return

    print(f"{len(videos)} clip(s) trouvé(s).\n")

    debug_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for index, (video_name, clip_id, clip_path) in enumerate(videos, 1):
        print(
            f"[{index}/{len(videos)}] "
            f"{video_name} / {clip_path.name}"
        )

        result = {
            "video": video_name,
            "clip": clip_path.name,
            "map": "INCONNUE",
            "destination": "",
            "statut": "INCONNUE",
        }

        try:
            map_name, debug_frame = analyze_video(clip_path, templates)

            if map_name is None:
                print("   -> Map inconnue : clip laissé sur place.")
                results.append(result)
                continue

            result["map"] = map_name

            destination_dir = maps_dir / map_name
            destination_dir.mkdir(parents=True, exist_ok=True)

            destination_name = (
                f"{video_name}_{clip_id}{clip_path.suffix.lower()}"
            )
            destination = destination_dir / destination_name
            result["destination"] = str(destination)

            if destination.exists():
                result["statut"] = "DESTINATION_EXISTANTE"
                print(
                    f"   -> Déjà présent : {destination}\n"
                    "      Aucun écrasement ; source conservée."
                )
            else:
                if CONFIG["move_clips"]:
                    shutil.move(str(clip_path), str(destination))
                    result["statut"] = "DEPLACE"
                else:
                    shutil.copy2(str(clip_path), str(destination))
                    result["statut"] = "COPIE"

                print(f"   -> {result['statut']} : {destination}")

            if debug_frame is not None:
                debug_file = debug_dir / (
                    f"{video_name}_{clip_id}_{map_name}.jpg"
                )
                if not cv2.imwrite(str(debug_file), debug_frame):
                    print(f"   [!] Image de debug non enregistrée : {debug_file}")

        except Exception as error:
            result["statut"] = "ERREUR"
            print(f"   [!] Erreur : {error}")

        results.append(result)

    with CONFIG["csv_output"].open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["video", "clip", "map", "destination", "statut"],
            delimiter=";",
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\n=== Terminé : {CONFIG['csv_output']} ===")


if __name__ == "__main__":
    main()
