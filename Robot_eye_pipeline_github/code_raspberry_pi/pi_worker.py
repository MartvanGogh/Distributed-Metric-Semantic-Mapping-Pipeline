import os
import shutil
import subprocess
import sys

# --- 1. DYNAMIC PIPELINE PATHS (Self-Contained) ---
PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))

VENV_PYTHON = "/home/....." #fill in the path to the venv on the raspberry pi
RECORD_SCRIPT = f"{PIPELINE_DIR}/record_euroc_auto.py"
WORKSPACE = f"{PIPELINE_DIR}/data"
ZIP_NAME = f"{PIPELINE_DIR}/roboteye_output.zip"

# Output Data inside the clean workspace
SPARSE_DIR = f"{WORKSPACE}/sparse_depths"
KEYFRAME_DIR = f"{WORKSPACE}/keyframes"
TRAJ_FILE = f"{WORKSPACE}/KeyFrameTrajectory.txt"
CAM_TRAJ_FILE = f"{WORKSPACE}/CameraTrajectory.txt"

# --- 2. EXTERNAL DEPENDENCIES ---
ORB_DIR = "/home/ORB_SLAM3" # fill in path to orb slam foler on pi
EXECUTABLE = f"{ORB_DIR}/Examples/Monocular-Inertial/mono_inertial_robot_eye_auto"
VOCAB = f"{ORB_DIR}/Vocabulary/ORBvoc.txt"
YAML = f"{ORB_DIR}/Examples/Monocular-Inertial/RaspRobotEye.yaml"

MIN_KEYFRAMES = 10


def run_command_live(command: str) -> None:
    """Runs a system command and streams the output directly to the terminal LIVE."""
    process = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    process.wait()


def cleanup_workspace() -> None:
    print("[Worker] Wiping old data for a clean run...")
    if os.path.exists(WORKSPACE):
        shutil.rmtree(WORKSPACE)
    if os.path.exists(ZIP_NAME):
        os.remove(ZIP_NAME)
        
    os.makedirs(WORKSPACE)
    os.makedirs(SPARSE_DIR)
    os.makedirs(KEYFRAME_DIR) 


def record_video(duration: str) -> None:
    """
    Triggers the external camera/IMU capture script via the target Python virtual environment.
    """
    print(f"[Worker] Activating old venv and starting {duration}s video capture...")
    os.environ["PYTHONPATH"] = "/home/....." #fill in the path to the venv on the raspberry pi
    # Pass the duration to the recording script
    run_command_live(f"{VENV_PYTHON} {RECORD_SCRIPT} {duration}")
    print("[Worker] Video captured.")


def run_orb_slam() -> None:
    print("[Worker] Launching ORB-SLAM3 in Headless Mode...")
    dataset_path = f"{WORKSPACE}/video_capture" 
    timestamps_file = f"{WORKSPACE}/video_capture/times.txt"
    
    os.environ["ROBOTEYE_WORKSPACE"] = WORKSPACE
    # Use the live streamer instead of os.system
    run_command_live(f"{EXECUTABLE} {VOCAB} {YAML} {dataset_path} {timestamps_file}")


def validate_slam() -> bool:
    if not os.path.exists(TRAJ_FILE):
        print("[Worker Error] Trajectory file not found. SLAM crashed.")
        return False
        
    with open(TRAJ_FILE, 'r') as f:
        lines = f.readlines()
        
    if len(lines) < MIN_KEYFRAMES:
        print(f"[Worker Error] SLAM failed. Only {len(lines)} keyframes generated.")
        return False
        
    print(f"[Worker] SLAM Successful! Generated {len(lines)} keyframes.")
    return True


def extract_keyframes() -> None:
    print("[Worker] Extracting RGB keyframes from raw video capture...")
    cam_data_dir = f"{WORKSPACE}/video_capture/mav0/cam0/data"
    
    if not os.path.exists(TRAJ_FILE):
        print("[Worker Error] Cannot extract keyframes: Trajectory file missing.")
        return

    all_images = [f for f in os.listdir(cam_data_dir) if f.endswith('.png')]
    image_timestamps = [int(f.replace('.png', '')) for f in all_images]
    
    if not image_timestamps:
        print("[Worker Error] No images found in capture directory!")
        return
        
    image_timestamps.sort()

    with open(TRAJ_FILE, 'r') as f:
        lines = f.readlines()

    extracted_count = 0
    for line in lines:
        if not line.strip(): continue
        
        parts = line.split()
        slam_ts_sec = float(parts[0])
        slam_ts_ns = slam_ts_sec * 1e9  
        
        closest_ts = min(image_timestamps, key=lambda x: abs(x - slam_ts_ns))
        img_name = f"{closest_ts}.png"
        
        src_path = os.path.join(cam_data_dir, img_name)
        dst_path = os.path.join(KEYFRAME_DIR, img_name)
        
        if os.path.exists(src_path) and not os.path.exists(dst_path):
            shutil.copy(src_path, dst_path)
            extracted_count += 1

    print(f"[Worker] Successfully extracted {extracted_count} keyframe images.")


def package_data() -> None:
    print("[Worker] Zipping sparse depths, trajectories, and keyframes...")
    staging_dir = f"{PIPELINE_DIR}/temp_zip_stage"
    
    if os.path.exists(staging_dir):
        shutil.rmtree(staging_dir)
    os.makedirs(staging_dir)
    
    shutil.copytree(SPARSE_DIR, f"{staging_dir}/sparse_depths")
    shutil.copytree(KEYFRAME_DIR, f"{staging_dir}/keyframes") 
    shutil.copy(TRAJ_FILE, staging_dir)
    shutil.copy(CAM_TRAJ_FILE, staging_dir)
    
    shutil.make_archive(ZIP_NAME.replace('.zip', ''), 'zip', staging_dir)
    shutil.rmtree(staging_dir)
    print(f"[Worker] Packaging complete: {ZIP_NAME}")


if __name__ == "__main__":
    capture_duration = sys.argv[1] if len(sys.argv) > 1 else "60"

    cleanup_workspace()
    record_video(capture_duration) # Pass it here!
    run_orb_slam()
    
    if validate_slam():
        extract_keyframes()
        package_data()
        sys.exit(0)
    else:
        sys.exit(1)