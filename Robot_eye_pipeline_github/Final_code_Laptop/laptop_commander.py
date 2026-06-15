import paramiko
import time
import os
import zipfile
import subprocess

# --- PI CONNECTION CONFIGURATION ---
PI_IP = "10.xxx.xx.xx"  # Put your Pi's IP address here
PI_USER = "username" # Put your Pi's username here
PI_PASS = "password" # Put your Pi's password here

# Point to the exact pipeline folder on the Pi
PI_PIPELINE_DIR = "/home/...../RobotEye2_RaspPi_pipeline" # Put your Pi's pipeline directory here
PI_ZIP_PATH = f"{PI_PIPELINE_DIR}/roboteye_output.zip"

# --- LAPTOP CONFIGURATION ---
LOCAL_EXTRACT_DIR = "./pi_incoming_data"

def trigger_pi() -> None:
    """
    Connects to the remote sensor node via SSH, triggers the data collection 
    and processing pipeline, and streams the live terminal output.
    """
    print(f"Connecting to Raspberry Pi at {PI_IP}...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        ssh.connect(PI_IP, username=PI_USER, password=PI_PASS)
        
        while True:
            # Ask for the recording duration
            duration_str = input("\n[Laptop] Enter recording duration in seconds (e.g., 60): ")
            if not duration_str.isdigit():
                print("[Laptop] Invalid input. Please enter a whole number.")
                continue
            
            input("[Laptop] Press ENTER to trigger the Pi to record and run SLAM...")
            print("[Laptop] Command sent. Waiting for Pi to finish (this may take a while)...")
            
            # Execute the worker script dynamically with the -u flag and duration argument
            stdin, stdout, stderr = ssh.exec_command(f"python3 -u {PI_PIPELINE_DIR}/pi_worker.py {duration_str}")
            
            # Print the Pi's terminal output LIVE to the laptop
            for line in iter(stdout.readline, ""):
                print(f"   {line.strip()}")
                
            exit_status = stdout.channel.recv_exit_status()
            
            if exit_status == 0:
                print("\n[Laptop] Pi signaled SUCCESS!")
                break
            else:
                print("\n[Laptop] Pi signaled FAILURE (Too fast? Blurry?). Let's try again.")
                for line in stderr:
                    print(f"   [Error details] {line.strip()}")
        
        # Once successful, download the zip
        print("[Laptop] Downloading zip file via SCP...")
        sftp = ssh.open_sftp()
        sftp.get(PI_ZIP_PATH, "incoming.zip")
        sftp.close()
        
    finally:
        ssh.close()

def process_on_laptop() -> None:
    """
    Extracts the downloaded dataset and launches the local semantic mapping pipeline.
    """
    print("[Laptop] Extracting data...")
    if not os.path.exists(LOCAL_EXTRACT_DIR):
        os.makedirs(LOCAL_EXTRACT_DIR)
        
    with zipfile.ZipFile("incoming.zip", 'r') as zip_ref:
        zip_ref.extractall(LOCAL_EXTRACT_DIR)
        
    print("[Laptop] Extraction complete. Launching Semantic Dense Mapper!")
    print("="*50)
    
    # Trigger your existing main.py pipeline
    subprocess.run(["python", "main.py"])

if __name__ == "__main__":
    trigger_pi()
    process_on_laptop()