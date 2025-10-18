import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import json
import array as arr

def parse_args():
    parser = argparse.ArgumentParser(description="cse 573 homework 4.")
    parser.add_argument(
        "--input_path", type=str, default="data/images_panaroma",
        help="path to images for panaroma construction")
    parser.add_argument(
        "--output_overlap", type=str, default="./task2_overlap.txt",
        help="path to the overlap result")
    parser.add_argument(
        "--output_panaroma", type=str, default="./task2_result.png",
        help="path to final panaroma image ")
    args = parser.parse_args()
    return args

def stitch(inp_path, imgmark, N=4, savepath=''):
    img_paths = [f"{inp_path}/{imgmark}_{i+1}.png" for i in range(N)]
    imgs = [cv2.resize(cv2.imread(p), (600, 400)) for p in img_paths]

    sift = cv2.SIFT_create()
    
    keypoints_list, descriptor_list = [], []

    for image in imgs:
        keypoints, descriptors = sift.detectAndCompute(image, None)
        keypoints_list.append(keypoints)
        descriptor_list.append(descriptors)

    overlap_arr = np.zeros((N, N), dtype=int)
    homography_map = {}

    for src_idx in range(N):
        for dst_idx in range(N):
            if src_idx == dst_idx:
                continue

            desc_src = descriptor_list[src_idx]
            desc_dst = descriptor_list[dst_idx]
            match_indices = []

            for i, src_vector in enumerate(desc_src):
                diffs = np.linalg.norm(desc_dst - src_vector, axis=1)
                if len(diffs) < 2:
                    continue
                nearest = np.argsort(diffs)
                if diffs[nearest[0]] < 0.75 * diffs[nearest[1]]:
                    match_indices.append((i, nearest[0]))

            if len(match_indices) >= 4:
                points_src = np.float32([keypoints_list[src_idx][a].pt for a, _ in match_indices]).reshape(-1, 1, 2)
                points_dst = np.float32([keypoints_list[dst_idx][b].pt for _, b in match_indices]).reshape(-1, 1, 2)
                H, _ = cv2.findHomography(points_dst, points_src, cv2.RANSAC, 5.0)

                if H is not None:
                    overlap_arr[src_idx][dst_idx] = 1
                    homography_map[(dst_idx, src_idx)] = H

    base_index = 1
    global_homographies = {base_index: np.eye(3)}
    processed = {base_index}
    queue = [base_index]

    while queue:
        ref = queue.pop(0)
        for idx in range(N):
            if idx in processed:
                continue
            if (idx, ref) in homography_map:
                global_homographies[idx] = global_homographies[ref] @ homography_map[(idx, ref)]
                queue.append(idx)
                processed.add(idx)
            elif (ref, idx) in homography_map:
                global_homographies[idx] = global_homographies[ref] @ np.linalg.inv(homography_map[(ref, idx)])
                queue.append(idx)
                processed.add(idx)

    canvas_height, canvas_width = 1600, 3000
    offset_x, offset_y = canvas_width // 3, canvas_height // 3
    vas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)

    for i in range(N):
        H = global_homographies.get(i)
        if H is None:
            continue
        translation = np.array([[1, 0, offset_x], [0, 1, offset_y], [0, 0, 1]])
        transformed = cv2.warpPerspective(imgs[i], translation @ H, (canvas_width, canvas_height))
        blend_mask = np.any(transformed > 0, axis=2)
        vas[blend_mask] = transformed[blend_mask]


    cv2.imwrite(savepath, vas)
    return overlap_arr


if __name__ == "__main__":
    args = parse_args()
    overlap_arr = stitch(args.input_path, 't2', N=4, savepath=args.output_panaroma)
    with open(args.output_overlap, 'w') as outfile:
        json.dump(overlap_arr.tolist(), outfile)