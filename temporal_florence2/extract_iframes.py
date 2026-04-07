#!/usr/bin/env python3
"""
I-Frame Extraction for Duke Dataset Videos
Extracts only I-frames from H.264 compressed videos to avoid compression artifacts.

Usage:
    python extract_iframes.py \
        --video_dir /path/to/raw_videos \
        --output_dir /path/to/iframes \
        --metadata_csv /path/to/duke_labels_full.csv
"""

import subprocess
import os
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import argparse
import json
from datetime import datetime


def extract_iframes_ffmpeg(video_path, output_dir, video_id):
    """
    Extract I-frames from a single video using FFmpeg.
    
    For Duke H.264 videos at 30 FPS with GOP size 15:
    - I-frame every 0.5 seconds (2 I-frames/sec)
    - This avoids compression artifacts from P-frames and B-frames
    
    Args:
        video_path: Path to input video file
        output_dir: Base directory for extracted frames
        video_id: Video identifier (e.g., '0104')
    
    Returns:
        tuple: (iframe_count, error_message)
    """
    output_dir = Path(output_dir) / video_id
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # FFmpeg command to extract only I-frames
    cmd = [
        'ffmpeg',
        '-i', str(video_path),
        '-vf', "select='eq(pict_type,I)'",  # Select only I-frames
        '-vsync', 'vfr',                     # Variable frame rate
        '-q:v', '2',                         # High quality (2-5 scale, 2 is best)
        '-f', 'image2',                      # Force image format
        str(output_dir / 'iframe_%04d.png')
    ]
    
    try:
        # Run FFmpeg with output suppression
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            timeout=300  # 5 minute timeout per video
        )
        
        # Count extracted frames
        iframe_files = list(output_dir.glob('iframe_*.png'))
        iframe_count = len(iframe_files)
        
        if iframe_count == 0:
            return 0, "No I-frames extracted (possibly corrupt video)"
        
        return iframe_count, None
        
    except subprocess.TimeoutExpired:
        return 0, "FFmpeg timeout (>5 minutes)"
    except subprocess.CalledProcessError as e:
        error_msg = e.stderr[-500:] if e.stderr else "Unknown FFmpeg error"
        return 0, error_msg
    except Exception as e:
        return 0, str(e)


def get_video_info(video_path):
    """
    Extract video metadata using ffprobe.
    
    Returns:
        dict: Video duration, fps, resolution, codec
    """
    cmd = [
        'ffprobe',
        '-v', 'quiet',
        '-print_format', 'json',
        '-show_streams',
        '-show_format',
        str(video_path)
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        
        # Find video stream
        video_stream = next(
            (s for s in data.get('streams', []) if s['codec_type'] == 'video'),
            None
        )
        
        if not video_stream:
            return None
        
        # Parse FPS (can be in different formats)
        fps_str = video_stream.get('r_frame_rate', '30/1')
        fps_num, fps_den = map(int, fps_str.split('/'))
        fps = fps_num / fps_den if fps_den != 0 else 30.0
        
        return {
            'duration': float(data.get('format', {}).get('duration', 0)),
            'fps': fps,
            'width': video_stream.get('width', 0),
            'height': video_stream.get('height', 0),
            'codec': video_stream.get('codec_name', 'unknown')
        }
    except Exception as e:
        print(f"Warning: Could not extract video info: {e}")
        return None


def process_all_videos(video_dir, output_dir, metadata_csv=None):
    """
    Process all Duke videos and extract I-frames.
    
    Args:
        video_dir: Directory containing raw video files
        output_dir: Directory to save extracted I-frames
        metadata_csv: Optional CSV file with video metadata
    
    Returns:
        pandas.DataFrame: Extraction results summary
    """
    video_dir = Path(video_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get list of video files
    if metadata_csv and Path(metadata_csv).exists():
        # Use metadata CSV to get official file list
        df = pd.read_csv(metadata_csv)
        video_files = df['File Name'].tolist()
    else:
        # Scan directory for video files
        video_files = [
            f.name for f in video_dir.glob('*')
            if f.suffix.lower() in ['.mp4', '.mov', '.m4v', '.avi']
        ]
    
    print(f"Found {len(video_files)} videos to process")
    
    results = []
    successful = 0
    failed = 0
    
    for filename in tqdm(video_files, desc="Extracting I-frames"):
        video_id = Path(filename).stem  # e.g., '0104' from '0104.mp4'
        
        # Handle potential file format variations
        video_path = video_dir / filename
        
        if not video_path.exists():
            # Try alternative extensions (prioritize .mp4)
            for ext in ['.mp4', '.mov', '.m4v']:
                alt_path = video_dir / f"{video_id}{ext}"
                if alt_path.exists():
                    video_path = alt_path
                    break
        
        # Skip if file still not found
        if not video_path.exists():
            print(f"\n⚠️  Warning: Video not found: {filename}")
            results.append({
                'video_id': video_id,
                'filename': filename,
                'iframe_count': 0,
                'duration': None,
                'fps': None,
                'resolution': None,
                'codec': None,
                'status': 'file_not_found',
                'error_message': 'File not found'
            })
            failed += 1
            continue
        
        # Skip .m4v files if corresponding .mp4 exists (0085 case)
        if video_path.suffix == '.m4v':
            mp4_path = video_path.with_suffix('.mp4')
            if mp4_path.exists():
                print(f"\n⚠️  Skipping {filename} (using .mp4 version instead)")
                continue
        
        # Get video metadata
        video_info = get_video_info(video_path)
        
        # Extract I-frames
        iframe_count, error = extract_iframes_ffmpeg(video_path, output_dir, video_id)
        
        # Prepare result record
        result = {
            'video_id': video_id,
            'filename': video_path.name,
            'iframe_count': iframe_count,
            'duration': video_info['duration'] if video_info else None,
            'fps': video_info['fps'] if video_info else None,
            'resolution': f"{video_info['width']}x{video_info['height']}" if video_info else None,
            'codec': video_info['codec'] if video_info else None,
            'status': 'success' if error is None else 'error',
            'error_message': error
        }
        
        results.append(result)
        
        if error is None:
            successful += 1
        else:
            failed += 1
            print(f"\n❌ Error processing {filename}: {error}")
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Save extraction summary
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = output_dir / f'extraction_summary_{timestamp}.csv'
    results_df.to_csv(summary_path, index=False)
    
    # Print summary statistics
    print(f"\n{'='*70}")
    print(f"I-FRAME EXTRACTION COMPLETE")
    print(f"{'='*70}")
    print(f"Total videos processed:     {len(results)}")
    print(f"✅ Successful:              {successful}")
    print(f"❌ Failed:                  {failed}")
    print(f"Total I-frames extracted:   {results_df['iframe_count'].sum():,}")
    print(f"Average I-frames per video: {results_df['iframe_count'].mean():.1f}")
    print(f"Min/Max I-frames:           {results_df['iframe_count'].min()}/{results_df['iframe_count'].max()}")
    print(f"\n📊 Summary saved to: {summary_path}")
    print(f"{'='*70}\n")
    
    # Print failed videos if any
    if failed > 0:
        print("Failed videos:")
        failed_df = results_df[results_df['status'] != 'success']
        for _, row in failed_df.iterrows():
            print(f"  - {row['filename']}: {row['error_message']}")
    
    return results_df


def main():
    parser = argparse.ArgumentParser(
        description='Extract I-frames from Duke dataset videos',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
    python extract_iframes.py \\
        --video_dir ~/temporal_florence2/data/raw_videos \\
        --output_dir ~/temporal_florence2/data/iframes \\
        --metadata_csv ~/temporal_florence2/data/metadata/duke_labels_full.csv
        """
    )
    
    parser.add_argument(
        '--video_dir',
        type=str,
        required=True,
        help='Directory containing raw Duke videos'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directory to save extracted I-frames'
    )
    
    parser.add_argument(
        '--metadata_csv',
        type=str,
        default=None,
        help='Path to duke_labels_full.csv (optional)'
    )
    
    args = parser.parse_args()
    
    # Verify FFmpeg is installed
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
    except FileNotFoundError:
        print("❌ Error: FFmpeg not found. Please install it:")
        print("   sudo apt install ffmpeg")
        return 1
    except Exception as e:
        print(f"❌ Error checking FFmpeg: {e}")
        return 1
    
    # Run extraction
    results_df = process_all_videos(
        args.video_dir,
        args.output_dir,
        args.metadata_csv
    )
    
    return 0 if (results_df['status'] == 'success').all() else 1


if __name__ == "__main__":
    exit(main())
