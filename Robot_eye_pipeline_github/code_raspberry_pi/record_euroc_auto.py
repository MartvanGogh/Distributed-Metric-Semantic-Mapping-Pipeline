import sys
import time
import os
import threading
import csv
import cv2
from smbus2 import SMBus
from picamera2 import Picamera2
from typing import Tuple

# --- 1. SETUP ---
# --- 1. SETUP ---
# Hardcoded for automated SSH execution (no input prompt!)
base_dir = "/home/....." # fill in the path to the video capture directory on the raspberry pi
mav0_path = os.path.join(base_dir, "mav0")

cam_data_dir = os.path.join(mav0_path, "cam0", "data")
imu_dir = os.path.join(mav0_path, "imu0")
times_txt_path = os.path.join(base_dir, "times.txt")

os.makedirs(cam_data_dir, exist_ok=True)
os.makedirs(imu_dir, exist_ok=True)

imu_csv_path = os.path.join(imu_dir, "data.csv")
cam_csv_path = os.path.join(mav0_path, "cam0", "data.csv")


# automation of how many seconds to record (default 60s)
try:
    DURATION = int(sys.argv[1])
except (IndexError, ValueError):
    DURATION = 60

# Separate flags to control exact start/stop times
is_imu_running = True
is_cam_running = False

class BMI088:
    def __init__(self, acc_addr: int = 0x19, gyro_addr: int = 0x69) -> None:
        """Initialize BMI088 sensor bus and basic registers.

        Args:
            acc_addr: I2C address of accelerometer
            gyro_addr: I2C address of gyroscope
        """
        self.bus = SMBus(1)
        self.acc_addr, self.gyro_addr = acc_addr, gyro_addr
        self.bus.write_byte_data(self.gyro_addr, 0x0F, 0x00) 
        self.bus.write_byte_data(self.acc_addr, 0x7D, 0x04) 
        time.sleep(0.1)
        self.bus.write_byte_data(self.acc_addr, 0x41, 0x01)
        time.sleep(0.1)

    def get_data(self) -> Tuple[float, float, float, float, float, float]:
        """Read gyro and accel data and return scaled values.

        Returns:
            Tuple of (gx, gy, gz, ax, ay, az)
        """
        a = self.bus.read_i2c_block_data(self.acc_addr, 0x12, 6)
        ax, ay, az = [self._combine(a[i], a[i+1]) / 5461.0 * 9.81 for i in range(0, 6, 2)]
        g = self.bus.read_i2c_block_data(self.gyro_addr, 0x02, 6)
        gx, gy, gz = [self._combine(g[i], g[i+1]) * (2000.0 / 32768.0) * 0.0174533 for i in range(0, 6, 2)]
        return gx, gy, gz, ax, ay, az

    def _combine(self, low: int, high: int) -> int:
        """Combine two bytes into a signed 16-bit integer."""
        val = (high << 8) | low
        return val - 65536 if val > 32767 else val
    
    # --- 3. RECORDING THREADS ---
def record_imu() -> None:
    """Thread function that continuously logs IMU readings to CSV.

    Uses the global `is_imu_running` flag to control stopping.
    """
    imu = BMI088()
    with open(imu_csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['#timestamp [ns]', 'w_x [rad/s]', 'w_y [rad/s]', 'w_z [rad/s]', 'a_x [m/s^2]', 'a_y [m/s^2]', 'a_z [m/s^2]'])
        
        while is_imu_running:
            ts = time.time_ns()
            gx, gy, gz, ax, ay, az = imu.get_data()
            writer.writerow([ts, gx, gy, gz, ax, ay, az])
            time.sleep(0.003) # Yield thread, log at ~300Hz

def record_camera() -> None:
    """Thread function that captures RGB frames from Picamera2 and logs timestamps.

    Uses the global `is_cam_running` flag to control stopping.
    """
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(
        main={"size": (640, 480), "format": "RGB888"}
    )
    picam2.configure(config)
    picam2.start()
    
    with open(cam_csv_path, 'w', newline='') as f_csv, open(times_txt_path, 'w') as f_txt:
        csv_writer = csv.writer(f_csv)
        csv_writer.writerow(['#timestamp [ns]', 'filename'])
        
        while is_cam_running:
            request = picam2.capture_request()
            ts = time.time_ns()
            frame_rgb = request.make_array("main")
            request.release()
            
            # Save as normal color image.
            # Picamera2 gives RGB, but OpenCV imwrite expects BGR.
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            filename = f"{ts}.png"
            cv2.imwrite(os.path.join(cam_data_dir, filename), frame_bgr)
            
            csv_writer.writerow([ts, filename])
            f_txt.write(f"{ts}\n")
            
            # Tiny sleep to ensure Python GIL allows IMU thread to run
            time.sleep(0.001)
            
    picam2.stop()

# --- 4. STAGGERED EXECUTION ---
if __name__ == "__main__":
    print("[1/4] Starting IMU to build pre-buffer...")
    t_imu = threading.Thread(target=record_imu)
    t_imu.start()
    
    # CRITICAL: Let IMU run for 2 seconds alone before camera starts
    time.sleep(2.0) 
    
    print(f"[2/4] Starting Camera. Recording for {DURATION}s...")
    print(">>> PERFORM THE 'S-CURVE' INITIALIZATION DANCE NOW! <<<")
    is_cam_running = True
    t_cam = threading.Thread(target=record_camera)
    t_cam.start()
    
    time.sleep(DURATION)
    
    print("[3/4] Stopping Camera...")
    is_cam_running = False
    t_cam.join()
    
    # CRITICAL: Let IMU run for 1 extra second after camera stops
    time.sleep(1.0)
    print("[4/4] Stopping IMU...")
    is_imu_running = False
    t_imu.join()
    
    # Fix the "Segmentation Fault" by removing blank lines at the end of times.txt
    with open(times_txt_path, 'r') as f:
        lines = f.readlines()
    with open(times_txt_path, 'w') as f:
        f.writelines([line for line in lines if line.strip()])
    
    print("\nSuccess! Dataset is perfectly formatted.")