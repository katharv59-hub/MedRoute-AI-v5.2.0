import os

DATASET_DIR = "dataset_merged"

def is_valid_box(parts):
    try:
        cls, x, y, w, h = map(float, parts)

        if not (0 <= x <= 1):
            return False
        if not (0 <= y <= 1):
            return False
        if not (0 < w <= 1):
            return False
        if not (0 < h <= 1):
            return False

        return True

    except:
        return False


def fix_labels(label_dir):

    fixed_files = 0
    removed_boxes = 0

    for file in os.listdir(label_dir):

        if not file.endswith(".txt"):
            continue

        path = os.path.join(label_dir, file)

        with open(path, "r") as f:
            lines = f.readlines()

        valid_lines = []

        for line in lines:

            parts = line.strip().split()

            if len(parts) != 5:
                removed_boxes += 1
                continue

            if is_valid_box(parts):
                valid_lines.append(line)
            else:
                removed_boxes += 1

        if len(valid_lines) != len(lines):

            with open(path, "w") as f:
                f.writelines(valid_lines)

            fixed_files += 1

    return fixed_files, removed_boxes


def main():

    print("=" * 50)
    print("Fixing invalid YOLO boxes...")
    print("=" * 50)

    train_labels = os.path.join(
        DATASET_DIR,
        "train",
        "labels"
    )

    valid_labels = os.path.join(
        DATASET_DIR,
        "valid",
        "labels"
    )

    t_files, t_boxes = fix_labels(train_labels)
    v_files, v_boxes = fix_labels(valid_labels)

    print("\nRESULT:")
    print("Train fixed files:", t_files)
    print("Train boxes removed:", t_boxes)

    print("Valid fixed files:", v_files)
    print("Valid boxes removed:", v_boxes)

    print("\nDone.")


if __name__ == "__main__":
    main()