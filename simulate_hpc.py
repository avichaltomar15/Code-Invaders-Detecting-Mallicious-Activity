import csv
import time
import sys

def main():
    if len(sys.argv) < 2:
        print("Usage: python simulate_hpc.py <path_to_csv>")
        sys.exit(1)

    csv_file = sys.argv[1]
    
    # Mapping based on project README and dataset headers
    # c2: BR_RET, c0: INST_RET, 729: DCACHE_ACCESS, 129: LOAD, 229: STORE, ff9a: MISS_LLC
    event_mapping = {
        'c2': 'BR_RET',
        'c0': 'INST_RET',
        '729': 'DCACHE_ACCESS',
        '129': 'LOAD',
        '229': 'STORE',
        'ff9a': 'MISS_LLC'
    }

    print(f" Performance counter stats for system wide (Streaming from {csv_file}):")
    print(f"{'# time':>18} {'counts':>15} {'events':<30}")
    print("-" * 65)

    try:
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            
            # Identify columns (ignore the 'type' label column)
            fields = reader.fieldnames
            if not fields:
                print("Error: Empty or invalid CSV file.")
                sys.exit(1)
                
            events = [f for f in fields if f != 'type']
            
            elapsed_time = 0.0
            interval = 0.010 # 10ms
            
            for row in reader:
                elapsed_time += interval
                for event in events:
                    value = row.get(event, "0")
                    try:
                        # format as number with commas
                        num_value = int(value)
                        formatted_value = f"{num_value:,}"
                    except ValueError:
                        formatted_value = value
                        
                    event_name = event_mapping.get(event, event)
                    
                    # Exact perf stat -I format approximation
                    print(f" {elapsed_time:15.9f} {formatted_value:>15}      {event_name:<30}")
                
                # Add a realistic delay to stream the data live
                time.sleep(interval)
                
    except FileNotFoundError:
        print(f"Error: Could not find file {csv_file}")
    except KeyboardInterrupt:
        print("\nSimulation stopped.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
