from utils import (read_video,
                   save_video,
                   measure_distance,
                   draw_player_stats,
                   convert_pixel_distance_to_meters
                   )
import constants
from trackers import PlayerTracker, BallTracker
from court_line_detector import CourtLineDetector
from mini_court import MiniCourt
import cv2
import pandas as pd
from copy import deepcopy
import argparse
import sys
import os


def main():
    """Main function to run tennis/volleyball analysis pipeline."""
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Tennis/Volleyball Analysis - Analyze sports videos with player and ball tracking')
    parser.add_argument('--input', '-i', type=str, default='input_videos/input_video.mp4',
                        help='Path to input video file')
    parser.add_argument('--output', '-o', type=str, default='output_videos/output_video.avi',
                        help='Path to output video file')
    parser.add_argument('--ball-model', type=str, default='models/yolo5_last.pt',
                        help='Path to ball detection model')
    parser.add_argument('--court-model', type=str, default='models/keypoints_model.pth',
                        help='Path to court keypoints model')
    parser.add_argument('--player-stub', type=str, default='tracker_stubs/player_detections.pkl',
                        help='Path to player detection cache (stub) file')
    parser.add_argument('--ball-stub', type=str, default='tracker_stubs/ball_detections.pkl',
                        help='Path to ball detection cache (stub) file')
    parser.add_argument('--use-stub', action='store_true', default=True,
                        help='Use cached detections if available')
    parser.add_argument('--no-stub', action='store_false', dest='use_stub',
                        help='Ignore cached detections and recompute')

    args = parser.parse_args()

    # Validate input file
    if not os.path.exists(args.input):
        print(f"Error: Input video file '{args.input}' not found.")
        sys.exit(1)

    # Validate model files
    if not os.path.exists(args.ball_model):
        print(f"Error: Ball detection model '{args.ball_model}' not found.")
        print("Please download the model from the link in README.md")
        sys.exit(1)

    if not os.path.exists(args.court_model):
        print(f"Error: Court keypoints model '{args.court_model}' not found.")
        print("Please download the model from the link in README.md")
        sys.exit(1)

    # Create output directory if needed
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    print(f"Reading video from: {args.input}")
    try:
        video_frames = read_video(args.input)
        print(f"Successfully loaded {len(video_frames)} frames")
    except Exception as e:
        print(f"Error reading video: {e}")
        sys.exit(1)

    # Detect Players and Ball
    print("Initializing trackers...")
    try:
        player_tracker = PlayerTracker(model_path='yolov8x')
        ball_tracker = BallTracker(model_path=args.ball_model)
    except Exception as e:
        print(f"Error loading tracking models: {e}")
        sys.exit(1)

    print("Detecting players...")
    player_detections = player_tracker.detect_frames(video_frames,
                                                     read_from_stub=args.use_stub,
                                                     stub_path=args.player_stub)

    print("Detecting ball...")
    ball_detections = ball_tracker.detect_frames(video_frames,
                                                 read_from_stub=args.use_stub,
                                                 stub_path=args.ball_stub)
    ball_detections = ball_tracker.interpolate_ball_positions(ball_detections)

    # Court Line Detector model
    print("Detecting court keypoints...")
    try:
        court_line_detector = CourtLineDetector(args.court_model)
    except Exception as e:
        print(f"Error loading court detection model: {e}")
        sys.exit(1)
    court_keypoints = court_line_detector.predict(video_frames[0])

    # choose players
    player_detections = player_tracker.choose_and_filter_players(court_keypoints, player_detections)

    # MiniCourt
    mini_court = MiniCourt(video_frames[0]) 

    # Detect ball shots
    ball_shot_frames= ball_tracker.get_ball_shot_frames(ball_detections)

    # Convert positions to mini court positions
    player_mini_court_detections, ball_mini_court_detections = mini_court.convert_bounding_boxes_to_mini_court_coordinates(player_detections, 
                                                                                                          ball_detections,
                                                                                                          court_keypoints)

    player_stats_data = [{
        'frame_num':0,
        'player_1_number_of_shots':0,
        'player_1_total_shot_speed':0,
        'player_1_last_shot_speed':0,
        'player_1_total_player_speed':0,
        'player_1_last_player_speed':0,

        'player_2_number_of_shots':0,
        'player_2_total_shot_speed':0,
        'player_2_last_shot_speed':0,
        'player_2_total_player_speed':0,
        'player_2_last_player_speed':0,
    } ]
    
    for ball_shot_ind in range(len(ball_shot_frames)-1):
        start_frame = ball_shot_frames[ball_shot_ind]
        end_frame = ball_shot_frames[ball_shot_ind+1]
        ball_shot_time_in_seconds = (end_frame-start_frame)/24 # 24fps

        # Get distance covered by the ball
        distance_covered_by_ball_pixels = measure_distance(ball_mini_court_detections[start_frame][1],
                                                           ball_mini_court_detections[end_frame][1])
        distance_covered_by_ball_meters = convert_pixel_distance_to_meters( distance_covered_by_ball_pixels,
                                                                           constants.DOUBLE_LINE_WIDTH,
                                                                           mini_court.get_width_of_mini_court()
                                                                           ) 

        # Speed of the ball shot in km/h
        speed_of_ball_shot = distance_covered_by_ball_meters/ball_shot_time_in_seconds * 3.6

        # player who the ball
        player_positions = player_mini_court_detections[start_frame]
        player_shot_ball = min( player_positions.keys(), key=lambda player_id: measure_distance(player_positions[player_id],
                                                                                                 ball_mini_court_detections[start_frame][1]))

        # opponent player speed
        opponent_player_id = 1 if player_shot_ball == 2 else 2
        distance_covered_by_opponent_pixels = measure_distance(player_mini_court_detections[start_frame][opponent_player_id],
                                                                player_mini_court_detections[end_frame][opponent_player_id])
        distance_covered_by_opponent_meters = convert_pixel_distance_to_meters( distance_covered_by_opponent_pixels,
                                                                           constants.DOUBLE_LINE_WIDTH,
                                                                           mini_court.get_width_of_mini_court()
                                                                           ) 

        speed_of_opponent = distance_covered_by_opponent_meters/ball_shot_time_in_seconds * 3.6

        current_player_stats= deepcopy(player_stats_data[-1])
        current_player_stats['frame_num'] = start_frame
        current_player_stats[f'player_{player_shot_ball}_number_of_shots'] += 1
        current_player_stats[f'player_{player_shot_ball}_total_shot_speed'] += speed_of_ball_shot
        current_player_stats[f'player_{player_shot_ball}_last_shot_speed'] = speed_of_ball_shot

        current_player_stats[f'player_{opponent_player_id}_total_player_speed'] += speed_of_opponent
        current_player_stats[f'player_{opponent_player_id}_last_player_speed'] = speed_of_opponent

        player_stats_data.append(current_player_stats)

    player_stats_data_df = pd.DataFrame(player_stats_data)
    frames_df = pd.DataFrame({'frame_num': list(range(len(video_frames)))})
    player_stats_data_df = pd.merge(frames_df, player_stats_data_df, on='frame_num', how='left')
    player_stats_data_df = player_stats_data_df.ffill()

    player_stats_data_df['player_1_average_shot_speed'] = player_stats_data_df['player_1_total_shot_speed']/player_stats_data_df['player_1_number_of_shots']
    player_stats_data_df['player_2_average_shot_speed'] = player_stats_data_df['player_2_total_shot_speed']/player_stats_data_df['player_2_number_of_shots']
    player_stats_data_df['player_1_average_player_speed'] = player_stats_data_df['player_1_total_player_speed']/player_stats_data_df['player_1_number_of_shots']
    player_stats_data_df['player_2_average_player_speed'] = player_stats_data_df['player_2_total_player_speed']/player_stats_data_df['player_2_number_of_shots']



    # Draw output
    ## Draw Player Bounding Boxes
    output_video_frames= player_tracker.draw_bboxes(video_frames, player_detections)
    output_video_frames= ball_tracker.draw_bboxes(output_video_frames, ball_detections)

    ## Draw court Keypoints
    output_video_frames  = court_line_detector.draw_keypoints_on_video(output_video_frames, court_keypoints)

    # Draw Mini Court
    output_video_frames = mini_court.draw_mini_court(output_video_frames)
    output_video_frames = mini_court.draw_points_on_mini_court(output_video_frames,player_mini_court_detections)
    output_video_frames = mini_court.draw_points_on_mini_court(output_video_frames,ball_mini_court_detections, color=(0,255,255))    

    # Draw Player Stats
    output_video_frames = draw_player_stats(output_video_frames,player_stats_data_df)

    ## Draw frame number on top left corner
    for i, frame in enumerate(output_video_frames):
        cv2.putText(frame, f"Frame: {i}",(10,30),cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Save output video
    print(f"Saving output video to: {args.output}")
    try:
        save_video(output_video_frames, args.output)
        print(f"Successfully saved output video!")
        print(f"Total frames processed: {len(output_video_frames)}")
    except Exception as e:
        print(f"Error saving video: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()