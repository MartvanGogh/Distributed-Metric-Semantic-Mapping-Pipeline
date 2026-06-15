import os
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
import bisect

# ==========================================
# --- SLAM PIPELINE CONTROL VARIABLES ---
# ==========================================

# Camera intrinsics
CONFIG_CAM_FX = 542.566
CONFIG_CAM_FY = 541.404
CONFIG_CAM_CX = 325.571
CONFIG_CAM_CY = 242.500
CONFIG_FLOOR_PLANE = 'xy'

# Visuals and map rendering
CONFIG_WALL_HEIGHT = 6.0          # [m] Total height of the room bounding walls.
CONFIG_GRID_SIZE = 0.5            # [m] Size of grid squares for the floor and walls.
CONFIG_DRAW_ORB_FEATURES = True  # Set True only for debugging the sparse ORB-SLAM skeleton.

# Object merging and tracking
CONFIG_DISTANCE_THRESHOLD = 0.35  # [m] Max center-drift for small objects before spawning a new instance.
CONFIG_OVERLAP_THRESHOLD = 0.13   # Minimum spatial overlap required to merge side-by-side objects.
CONFIG_MIN_OBSERVATIONS = 4       # Minimum frames an object must be observed to survive the robustness filter.
CONFIG_MAX_INVISIBLE = 200        # Frames an object can be unseen before removal.
CONFIG_OVERLAP_DISTANCE = 0.20
CONFIG_MERGE_DISTANCE = 0.10

# ICP alignment settings
CONFIG_ICP_SPARSE_REACH = 0.9     # [m] Reach for snapping to the sparse ORB-SLAM skeleton.
CONFIG_ICP_DENSE_REACH = 2.0      # [m] Reach for aligning dense object shapes.

# Processing control
# Use None for a full run. Use a small integer only for quick debugging.
MAX_FRAMES_TO_PROCESS = 20

# Debug image export. Keep False for pipeline use.
CONFIG_SAVE_DEBUG_OVERLAYS = False
DEBUG_OUTPUT_DIR = "./debug_overlays"

# Input data location. This is the folder where laptop_commander.py extracts the Raspberry Pi output.
INCOMING_DATA_DIR = "./pi_incoming_data"
TRAJ_FILE = os.path.join(INCOMING_DATA_DIR, "KeyFrameTrajectory.txt")
IMAGES_DIR = os.path.join(INCOMING_DATA_DIR, "keyframes")
SPARSE_DIR = os.path.join(INCOMING_DATA_DIR, "sparse_depths")


#these can be used for seperate testing -> replace the path to data locations
#TRAJ_FILE = r"C:\Users\.....\KeyFrameTrajectory.txt"
#IMAGES_DIR = r"C:\Users\.....\results_4\mav0\cam0\data"
#SPARSE_DIR = r"C:\Users\.....\results_final_4\sparse_depths"


# ==========================================

from perception import SemanticPerception
from depth import GPUDepthEstimator
from mapping import SemanticDenseMapper


def get_4x4_pose(x, y, z, qx, qy, qz, qw):
    """
    Converts a 3D translation and quaternion rotation from ORB-SLAM3 into a
    4x4 homogeneous transformation matrix for Open3D.
    """
    pose = np.eye(4)
    rot_matrix = R.from_quat([qx, qy, qz, qw]).as_matrix()
    pose[0:3, 0:3] = rot_matrix
    pose[0:3, 3] = [x, y, z]
    return pose


def find_closest_timestamp(target, all_timestamps):
    """
    Finds the closest image timestamp to a trajectory timestamp using binary search.
    """
    idx = bisect.bisect_left(all_timestamps, target)
    if idx == 0:
        return all_timestamps[0]
    if idx == len(all_timestamps):
        return all_timestamps[-1]

    before = all_timestamps[idx - 1]
    after = all_timestamps[idx]
    return after if after - target < target - before else before


def load_sparse_points(sparse_file):
    """
    Loads sparse ORB-SLAM feature/depth points from a text file.
    Expected format per line: u v z
    """
    sparse_points = []
    if not os.path.exists(sparse_file):
        return sparse_points

    with open(sparse_file, 'r') as sf:
        for s_line in sf:
            s_parts = s_line.strip().split()
            if len(s_parts) == 3:
                sparse_points.append([
                    float(s_parts[0]),
                    float(s_parts[1]),
                    float(s_parts[2])
                ])
    return sparse_points


def count_sparse_points_inside_masks(sparse_points, semantic_objects, image_shape):
    """
    Counts how many sparse ORB-SLAM points lie inside at least one YOLO mask.
    This is printed as a useful pipeline diagnostic without saving debug images.
    """
    pts_inside_mask = 0
    height, width = image_shape[:2]

    for pt in sparse_points:
        u, v = int(pt[0]), int(pt[1])
        if 0 <= v < height and 0 <= u < width:
            if any(obj["binary_mask"][v, u] > 0 for obj in semantic_objects):
                pts_inside_mask += 1

    return pts_inside_mask


def save_debug_overlay(rgb_image, sparse_points, semantic_objects, frame_idx):
    """
    Saves a YOLO-mask and sparse-point overlay for debugging. Disabled by default.
    """
    os.makedirs(DEBUG_OUTPUT_DIR, exist_ok=True)

    debug_img = rgb_image.copy()
    if len(semantic_objects) > 0:
        mask_overlay = np.zeros_like(debug_img)
        for obj in semantic_objects:
            mask = obj["binary_mask"]
            color = np.random.randint(0, 255, (3,)).tolist()
            mask_overlay[mask > 0] = color
        cv2.addWeighted(mask_overlay, 0.5, debug_img, 0.5, 0, debug_img)

    for pt in sparse_points:
        u, v = int(pt[0]), int(pt[1])
        if 0 <= v < debug_img.shape[0] and 0 <= u < debug_img.shape[1]:
            in_mask = any(obj["binary_mask"][v, u] > 0 for obj in semantic_objects)
            color = (0, 255, 0) if in_mask else (0, 0, 255)
            radius = 3 if in_mask else 2
            cv2.circle(debug_img, (u, v), radius, color, -1)

    debug_filename = os.path.join(DEBUG_OUTPUT_DIR, f"debug_overlay_{frame_idx:04d}.png")
    cv2.imwrite(debug_filename, debug_img)


def main():
    """
    Executes the semantic dense mapping pipeline by fusing ORB-SLAM3 trajectory
    data, YOLOv8 semantic segmentation, and MiDaS depth estimation.
    """
    print("=== Initializing Semantic Dense Mapping Pipeline ===")

    if not os.path.exists(TRAJ_FILE):
        raise FileNotFoundError(f"Trajectory file not found: {TRAJ_FILE}")
    if not os.path.isdir(IMAGES_DIR):
        raise FileNotFoundError(f"Image directory not found: {IMAGES_DIR}")
    if not os.path.isdir(SPARSE_DIR):
        raise FileNotFoundError(f"Sparse-depth directory not found: {SPARSE_DIR}")

    perceptor = SemanticPerception(target_classes=None)
    depth_estimator = GPUDepthEstimator()
    mapper = SemanticDenseMapper(
        fx=CONFIG_CAM_FX,
        fy=CONFIG_CAM_FY,
        cx=CONFIG_CAM_CX,
        cy=CONFIG_CAM_CY,
        floor_plane=CONFIG_FLOOR_PLANE,
        distance_thresh=CONFIG_DISTANCE_THRESHOLD,
        overlap_thresh=CONFIG_OVERLAP_THRESHOLD,
        min_obs=CONFIG_MIN_OBSERVATIONS,
        max_inv=CONFIG_MAX_INVISIBLE,
        icp_sparse_reach=CONFIG_ICP_SPARSE_REACH,
        icp_dense_reach=CONFIG_ICP_DENSE_REACH,
        wall_height=CONFIG_WALL_HEIGHT,
        grid_size=CONFIG_GRID_SIZE,
        overlap_distance=CONFIG_OVERLAP_DISTANCE,
        merge_distance=CONFIG_MERGE_DISTANCE,
        draw_orb_features=CONFIG_DRAW_ORB_FEATURES
    )

    print("Pre-scanning image folder for timestamp matching...")
    image_files = [f for f in os.listdir(IMAGES_DIR) if f.endswith('.png')]
    folder_timestamps = sorted([int(f.split('.')[0]) for f in image_files])
    if len(folder_timestamps) == 0:
        raise RuntimeError(f"No .png keyframe images found in: {IMAGES_DIR}")

    print("\n=== Reading Trajectory ===")
    with open(TRAJ_FILE, 'r') as f:
        lines = f.readlines()

    frames_processed = 0
    frame_limit_label = MAX_FRAMES_TO_PROCESS if MAX_FRAMES_TO_PROCESS is not None else "all"

    for line in lines:
        if MAX_FRAMES_TO_PROCESS is not None and frames_processed >= MAX_FRAMES_TO_PROCESS:
            break

        parts = line.strip().split()
        if len(parts) != 8:
            continue

        traj_text = parts[0]
        if '.' in traj_text:
            integer_part, frac_part = traj_text.split('.', 1)
            if len(integer_part) >= 17:
                traj_time_ns = int(integer_part)
            else:
                frac_part = frac_part.ljust(9, '0')[:9]
                traj_time_ns = int(integer_part) * 10**9 + int(frac_part)
        else:
            traj_time_ns = int(traj_text)

        traj_time_s = traj_time_ns / 1e9
        best_match_time = find_closest_timestamp(traj_time_ns, folder_timestamps)
        img_filename = f"{best_match_time}.png"
        img_path = os.path.join(IMAGES_DIR, img_filename)
        diff_ns = abs(traj_time_ns - best_match_time)

        rgb_image = cv2.imread(img_path)
        if rgb_image is None:
            print(f"[Warning] Failed to load image: {img_filename}")
            continue

        print(f"\n-> Frame {frames_processed + 1}/{frame_limit_label}")
        print(f"   Trajectory Time: {traj_time_ns} ns ({traj_time_s:.6f} s)")
        print(f"   Matched Image  : {img_filename} (Diff: {diff_ns} ns)")

        formatted_time = f"{best_match_time / 1e9:.6f}"
        sparse_file = os.path.join(SPARSE_DIR, f"{formatted_time}.txt")
        sparse_points = load_sparse_points(sparse_file)

        if not os.path.exists(sparse_file):
            print(f"   [Warning] No sparse depth file found for matched image time {formatted_time}")
        else:
            print(f"   Matched sparse file: {formatted_time}.txt")

        semantic_data = perceptor.segment_objects(rgb_image)
        semantic_objects = semantic_data["objects_found"]
        depth_map = depth_estimator.estimate_depth(
            rgb_image,
            sparse_points=sparse_points,
            semantic_objects=semantic_objects
        )

        pts_inside_mask = count_sparse_points_inside_masks(
            sparse_points,
            semantic_objects,
            rgb_image.shape
        )
        print(f"   [Info] {pts_inside_mask}/{len(sparse_points)} sparse points landed inside YOLO masks.")

        if CONFIG_SAVE_DEBUG_OVERLAYS:
            save_debug_overlay(rgb_image, sparse_points, semantic_objects, frames_processed)

        if len(semantic_objects) > 0:
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
            imu_pose = get_4x4_pose(x, y, z, qx, qy, qz, qw)

            # IMU-to-camera extrinsics from Kalibr calibration: T_b_c1.
            # ORB-SLAM3 exports the IMU trajectory, so this converts it to the camera pose.
            T_bc = np.array([
                [0.99990567, -0.01100421,  0.00821968,  0.02187483],
                [-0.00778744,  0.03876306,  0.99921808,  0.05285852],
                [-0.01131423, -0.99918784,  0.03867370,  0.02728052],
                [0.0,          0.0,          0.0,         1.0]
            ])

            camera_pose = imu_pose @ T_bc
            mapper.process_frame(rgb_image, depth_map, camera_pose, semantic_objects, sparse_points)
        else:
            print("   No semantic objects detected. Skipping mapping for this frame.")

        frames_processed += 1

    print("\n=== Launching Map Viewer ===")
    mapper.finalize_and_visualize()


if __name__ == "__main__":
    main()
