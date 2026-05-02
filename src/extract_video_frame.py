import argparse

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract one frame from a video.")
    parser.add_argument("--video", default="drawer.mp4", help="Path to the input video.")
    parser.add_argument("--frame", type=int, required=True, help="Frame index to extract.")
    parser.add_argument(
        "--output",
        default="extracted_frame.png",
        help="Path to save the extracted frame.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cap = cv2.VideoCapture(args.video)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"video size: {width}x{height}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"failed to read frame {args.frame}")

    cv2.imwrite(args.output, frame)
    cap.release()

    print(f"saved frame {args.frame} to {args.output}")


if __name__ == "__main__":
    main()
