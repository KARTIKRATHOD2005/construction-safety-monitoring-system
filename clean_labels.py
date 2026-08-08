import os

def clean_labels(folder):
    for root, _, files in os.walk(folder):
        for file in files:
            if file.endswith(".txt"):
                path = os.path.join(root, file)

                with open(path, "r") as f:
                    lines = f.readlines()

                new_lines = []
                for line in lines:
                    cls = int(line.split()[0])
                    if cls <= 2:   # keep only 0,1,2
                        new_lines.append(line)

                with open(path, "w") as f:
                    f.writelines(new_lines)

# Run for both train and valid
clean_labels("dataset/train/labels")
clean_labels("dataset/valid/labels")

print("✅ Labels cleaned successfully!")