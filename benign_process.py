import os
import time
import random
import urllib.request

def cpu_task():
    """Simulate CPU workload by sorting a large array of random floats."""
    arr = [random.random() for _ in range(300000)]
    arr.sort()

def io_task():
    """Simulate I/O workload by writing and reading a temporary text file."""
    filename = f"temp_benign_{random.randint(1000,9999)}.txt"
    try:
        with open(filename, "w") as f:
            for _ in range(5000):
                f.write("Just some normal, benign system text.\n")
        
        with open(filename, "r") as f:
            _ = f.readlines()
            
    finally:
        if os.path.exists(filename):
            os.remove(filename)

def network_task():
    """Simulate network workload by making a simple HTTP GET request."""
    try:
        # A lightweight URL to avoid spamming real websites heavily
        req = urllib.request.Request("http://example.com", headers={'User-Agent': 'Mozilla/5.0'})
        urllib.request.urlopen(req, timeout=2)
    except Exception:
        pass

def simulate_benign_activity():
    print("==================================================")
    print(" BENIGN ACTIVITY SIMULATOR STARTED")
    print("==================================================")
    print("[*] Simulating normal system activities: CPU, I/O, Network...")
    
    try:
        while True:
            task = random.choice([cpu_task, io_task, network_task])
            print(f"[*] Running benign task: {task.__name__} ...", end="", flush=True)
            
            start_time = time.time()
            task()
            elapsed = time.time() - start_time
            
            print(f" done ({elapsed:.3f}s)")
            
            # Sleep randomly between 0.1 to 1.5 seconds to make it look organic
            time.sleep(random.uniform(0.1, 1.5))
            
    except KeyboardInterrupt:
        print("\n[*] Benign simulation stopped by user.")

if __name__ == "__main__":
    simulate_benign_activity()
