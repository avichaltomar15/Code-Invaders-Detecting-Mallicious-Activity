import os
import time
import shutil
from cryptography.fernet import Fernet

def generate_dummy_files(target_dir, num_files=20, file_size_mb=2):
    print(f"[*] Generating {num_files} dummy files ({file_size_mb}MB each) in {target_dir}...")
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
    
    file_paths = []
    for i in range(num_files):
        path = os.path.join(target_dir, f"important_document_{i}.dat")
        with open(path, "wb") as f:
            f.write(os.urandom(file_size_mb * 1024 * 1024))
        file_paths.append(path)
    return file_paths

def emulate_ransomware(file_paths):
    print("\n[!] Starting ransomware emulation (AES Encryption)...")
    key = Fernet.generate_key()
    cipher = Fernet(key)
    
    start_time = time.time()
    for path in file_paths:
        try:
            with open(path, "rb") as f:
                data = f.read()
            
            encrypted_data = cipher.encrypt(data)
            
            with open(path + ".encrypted", "wb") as f:
                f.write(encrypted_data)
                
            os.remove(path)
            print(f"  [x] Encrypted: {path}")
        except Exception as e:
            print(f"  [-] Failed to encrypt {path}: {e}")
            
    elapsed = time.time() - start_time
    print(f"[!] Emulation phase complete in {elapsed:.2f} seconds.")

if __name__ == "__main__":
    target_directory = "dummy_data_ransom"
    
    print("==================================================")
    print(" RANSOMWARE EMULATOR STARTED (HIGH CPU/IO EXPECTED)")
    print("==================================================")
    
    try:
        while True:
            # Generate fresh files
            files = generate_dummy_files(target_directory, num_files=30, file_size_mb=1)
            
            print("[*] Waiting 1 second before starting encryption storm...")
            time.sleep(1)
            
            # Encrypt them all
            emulate_ransomware(files)
            
            # Clean up the encrypted files to avoid filling up the disk
            print("[*] Cleaning up encrypted files for the next loop...\n")
            shutil.rmtree(target_directory)
            
    except KeyboardInterrupt:
        print("\n[!] Ransomware emulation stopped by user.")
        if os.path.exists(target_directory):
            shutil.rmtree(target_directory)
            print("[*] Cleaned up dummy files.")
