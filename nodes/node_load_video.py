"""Load Video Pixaroma — upload/pick a video, decode it to a frame batch plus
audio and metadata, with a built-in <video> preview on the node body.

The partner to Save Mp4 Pixaroma: Load Video's `frames`/`audio` outputs wire
straight into Save Mp4's `video_frames`/`audio` inputs. Decode + audio logic
lives in nodes/_video_helpers.py (PyAV primary, imageio fallback, ffmpeg for
audio) so the node file stays thin.
"""

import os

import folder_paths

from ._video_helpers import VIDEO_EXTS, VideoTooBigError, decode, extract_audio, probe_meta, trim_audio
from ._core_video import make_components_video, make_file_video


def _list_input_videos():
    """Video files in ComfyUI's input/ folder (walked recursively so uploads in
    input/pixaroma/ and any user subfolders appear). Paths are relative to
    input/ with forward slashes, matching folder_paths.get_annotated_filepath."""
    input_dir = folder_paths.get_input_directory()
    files = []
    if os.path.isdir(input_dir):
        for root, _dirs, fnames in os.walk(input_dir):
            rel_root = os.path.relpath(root, input_dir)
            for fname in fnames:
                ext = fname.rsplit(".", 1)[-1].lower() if "." in fname else ""
                if ext not in VIDEO_EXTS:
                    continue
                rel = fname if rel_root == "." else os.path.join(rel_root, fname)
                files.append(rel.replace("\\", "/"))
    return sorted(files)


# Output slots, as js/load_video reports them (RETURN_NAMES order).
_OUT_FRAMES = 1
_OUT_AUDIO = 2


def _parse_wired(value):
    """The set of output slots the graph uses, from the hidden input, or None
    when it was not sent (then everything counts as used)."""
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return set()
    try:
        return {int(p) for p in text.split(",") if p.strip() != ""}
    except ValueError:
        return None


def _window_count(total, skip, max_frames, after):
    """How many frames decode() would return, from the header frame count.
    Same window rules as decode(): with `after`, Max frames counts after the
    skip; without it, from the start."""
    if max_frames > 0:
        end = skip + max_frames if after else max_frames
        if total > 0:
            end = min(end, total)
    else:
        end = total
    return max(0, end - skip)


def _is_whole_clip(path, frame_count):
    """True when `frame_count` frames is the whole clip (Max frames set but at
    or above the clip's length), so the `video` output can stay untrimmed and be
    copied on save. Reads the header only; any doubt = False (trim, still
    correct, just re-encoded)."""
    try:
        total = int(probe_meta(path).get("frame_count") or 0)
    except Exception:
        return False
    return total > 0 and int(frame_count) >= total


class PixaromaLoadVideo:
    DESCRIPTION = (
        "Load Video Pixaroma - upload or pick a video and decode it to a frame "
        "batch, with a built-in video preview on the node so you can watch the "
        "source without leaving ComfyUI. The size of the chosen video is shown "
        "on the top left of the node, beside the outputs.\n\n"
        "Outputs: video (ComfyUI's own video type), video_frames (the video as "
        "an image batch), audio, frame_count, fps, width, height and duration - so you usually do not need a separate video-info node. "
        "Pairs with Save Mp4 Pixaroma: wire video_frames and audio straight "
        "across, or the single video output into its video input.\n\n"
        "The video output points at the file itself, cut by Skip first frames "
        "and Max frames, so saving it is fast: Save Mp4 Pixaroma or ComfyUI's "
        "Save Video copy an uncut clip without re-encoding it. When Force FPS "
        "or Custom width/height change the frames, the video output carries "
        "those changed frames instead (saving it then encodes them).\n\n"
        "Loading controls: Max frames sets how many frames to load (a safety "
        "valve for long clips), Skip first frames trims the front, and "
        "max_frames_after_skip says whether Max frames counts after the skip "
        "(on: Max 100 + Skip 5 = 100 frames) or from the start (off: 95). "
        "Force FPS resamples to a steady frame rate, and Custom "
        "width/height resize each frame (set both to crop-to-fill that size "
        "without stretching).\n\n"
        "Reads with PyAV when available, otherwise imageio; audio is pulled with "
        "ffmpeg. No extra setup is needed on most ComfyUI installs."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": (_list_input_videos(), {
                    "tooltip": "The video to load from ComfyUI's input folder. Use the 'choose video to upload' button, or pick one from the dropdown (and the arrows to flip through)."}),
                "max_frames": ("INT", {"default": 0, "min": 0, "max": 100000, "step": 1,
                    "tooltip": "How many frames to load. 0 = load all of them. With 'max_frames_after_skip' on, you get exactly this many frames after the skipped ones (Max 100 with Skip 5 gives 100). With it off, it counts from the start of the video, so Max 100 with Skip 5 gives 95. A clip too big for your free memory stops with a message giving the Max frames that fits."}),
                "force_fps": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 240.0, "step": 1.0,
                    "tooltip": "Force a steady frames-per-second by dropping or duplicating frames (e.g. a 60fps clip forced to 24). 0 = keep the video's original rate. AI video models usually expect a fixed rate like 24."}),
                "skip_first_frames": ("INT", {"default": 0, "min": 0, "max": 100000, "step": 1,
                    "tooltip": "Skip this many frames from the start, like trimming an intro. 0 = start at the beginning. The sound is cut the same way, so it stays in sync. See 'max_frames_after_skip' for how this works with Max frames."}),
                "custom_width": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1,
                    "tooltip": "Resize frames as they load. 0 = keep the original. Set only width OR only height to scale proportionally. Set BOTH to crop-to-fill that exact size: it scales to fill the box, keeps the picture's proportions, and trims the overflow (like Resize Crop). It never stretches."}),
                "custom_height": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1,
                    "tooltip": "Resize frames as they load. 0 = keep the original. Set only width OR only height to scale proportionally. Set BOTH to crop-to-fill that exact size: it scales to fill the box, keeps the picture's proportions, and trims the overflow (like Resize Crop). It never stretches."}),
            },
            "optional": {
                # Added 2026-11-19 (load-video.md #20). OPTIONAL so a saved API
                # prompt without it still runs, with the old behaviour (False).
                # A fresh node shows True; js/load_video turns it off for a
                # workflow saved before it existed.
                "max_frames_after_skip": ("BOOLEAN", {"default": True,
                    "label_on": "on", "label_off": "off",
                    "tooltip": "On: Max frames is how many frames you get AFTER the skip, so Max 100 with Skip 5 gives exactly 100 (handy when Max frames comes from a node that gives the frame count a video model needs). Off: Max frames counts from the start of the video, so Max 100 with Skip 5 gives 95 (how workflows saved before this switch keep working). Max frames 0 loads everything either way."}),
            },
            # Which outputs the graph actually uses, written into the prompt by
            # js/load_video at Run time (graphToPrompt) from the FINAL prompt -
            # after bypass, reroutes and subgraphs are resolved, so it is exactly
            # what the server will run. A hidden input, not a widget: it adds
            # nothing to widgets_values (positional, load-video.md #20), and as a
            # prompt input it is part of ComfyUI's cache key, so wiring
            # video_frames later re-runs this node instead of reusing a result
            # that has no frames. Absent (API scripts, an older frontend) = every
            # output is treated as used, the old behaviour.
            "hidden": {"PixWiredOutputs": "STRING"},
        }

    CATEGORY = "👑 Pixaroma/🖼️ Image"
    # `video` is FIRST. Links are saved by output INDEX, so a workflow saved
    # with the older order (no `video`, or `video` last) would put every wire
    # on the wrong output: js/load_video (migrateOutputOrder) moves each saved
    # wire to the output with the same NAME when the workflow opens. An API
    # prompt saved before this change has no such repair - re-export it.
    RETURN_TYPES = ("VIDEO", "IMAGE", "AUDIO", "INT", "FLOAT", "INT", "INT", "FLOAT")
    RETURN_NAMES = ("video", "video_frames", "audio", "frame_count", "fps", "width", "height", "duration")
    OUTPUT_TOOLTIPS = (
        "The clip as ComfyUI's own video type (with its sound), for Save Mp4 Pixaroma's video input, ComfyUI's Save Video, Video Slice and other video nodes. Saving an uncut clip from here is a copy, not a re-encode. When video_frames is not wired, no frames are decoded at all and the node loads almost instantly.",
        "The video as a batch of image frames, after any trim and resize.",
        "The video's soundtrack (no audio is passed on if the file has none). Wire into Save Mp4 to keep the sound.",
        "How many frames were loaded.",
        "Frames per second of the loaded clip (matches Force FPS when set).",
        "Frame width in pixels, after any resize.",
        "Frame height in pixels, after any resize.",
        "Length of the loaded clip in seconds.",
    )
    FUNCTION = "load"

    def load(self, video, max_frames=0, force_fps=0.0, skip_first_frames=0,
             custom_width=0, custom_height=0, max_frames_after_skip=False,
             PixWiredOutputs=None):
        if not video:
            raise ValueError(
                "[Pixaroma] Load Video — no video selected. Click 'choose video "
                "to upload' or pick one from the dropdown."
            )
        path = folder_paths.get_annotated_filepath(video)
        if not path or not os.path.exists(path):
            raise ValueError(f"[Pixaroma] Load Video — file not found: {video}")

        wired = _parse_wired(PixWiredOutputs)
        frames_changed = (float(force_fps or 0) > 0 or int(custom_width or 0) > 0
                          or int(custom_height or 0) > 0)
        # video_frames not used, and the `video` output can point at the file
        # (frames not resampled or resized): skip decoding entirely.
        if wired is not None and _OUT_FRAMES not in wired and not frames_changed:
            fast = self._load_without_frames(
                path, skip_first_frames, max_frames, bool(max_frames_after_skip),
                want_audio=_OUT_AUDIO in wired,
            )
            if fast is not None:
                return fast

        try:
            result = decode(
                path,
                max_frames=max_frames,
                force_fps=force_fps,
                skip_first=skip_first_frames,
                custom_w=custom_width,
                custom_h=custom_height,
                max_after_skip=bool(max_frames_after_skip),
            )
        except VideoTooBigError as e:
            # A plain ValueError: ComfyUI titles the error with the class's full
            # module path otherwise (load-video.md #18).
            raise ValueError(str(e)) from None
        audio = extract_audio(path)
        # The sound follows the frames: Skip first frames moves its start and Max
        # frames its end, both counted at the output fps (load-video.md #14).
        fps_out = float(result["fps"] or 0.0)
        if audio is not None and fps_out > 0:
            audio = trim_audio(audio, max(0, int(skip_first_frames or 0)) / fps_out,
                               result["frame_count"] / fps_out)

        print(
            f"[Pixaroma] Load Video — {os.path.basename(path)}: "
            f"{result['frame_count']} frames @ {result['fps']:.3f}fps, "
            f"{result['width']}x{result['height']}, {result['duration']:.3f}s"
            f"{' +audio' if audio else ''}"
        )
        video_out = self._video_output(
            path, result, audio, skip_first_frames, max_frames,
            force_fps, custom_width, custom_height,
        )

        return (
            video_out, result["frames"], audio, result["frame_count"], result["fps"],
            result["width"], result["height"], result["duration"],
        )

    def _load_without_frames(self, path, skip_first_frames, max_frames,
                             max_after_skip, want_audio):
        """Load Video without decoding a single frame, for a graph that uses
        only the `video` output and/or the info outputs. Reads the header,
        builds the file-backed video, pulls the sound only when it is wired.
        Returns the node's outputs (video_frames = None, nothing reads it), or
        None to fall back to a normal decode when the header cannot be trusted.
        """
        try:
            meta = probe_meta(path)
        except Exception as e:
            print(f"[Pixaroma] Load Video - could not read the header ({e}); "
                  f"decoding the frames instead.")
            return None
        fps = float(meta.get("fps") or 0.0)
        total = int(meta.get("frame_count") or 0)
        if fps <= 0 or total <= 0:
            return None

        skip = max(0, int(skip_first_frames or 0))
        maxf = max(0, int(max_frames or 0))
        count = _window_count(total, skip, maxf, max_after_skip)
        if count <= 0:
            raise ValueError(
                f"[Pixaroma] Load Video - Skip first frames ({skip}) is more "
                f"than {os.path.basename(path)} has, so no frames are left. "
                f"Lower Skip first frames and try again.")
        cut = skip > 0 or count < total
        start = skip / fps if cut else 0.0
        duration = count / fps
        video_out = make_file_video(path, start, duration if cut else 0.0)
        if video_out is None:
            return None

        # Display size, with a phone clip's rotation tag applied (core does
        # that in get_dimensions; the raw header does not).
        width, height = int(meta.get("width") or 0), int(meta.get("height") or 0)
        try:
            width, height = (int(x) for x in video_out.get_dimensions())
        except Exception:
            pass

        audio = None
        if want_audio:
            audio = extract_audio(path)
            if audio is not None:
                audio = trim_audio(audio, skip / fps, count / fps)

        print(f"[Pixaroma] Load Video [no frames] - {os.path.basename(path)}: "
              f"video_frames is not wired, so no frames were decoded "
              f"({count} frames @ {fps:.3f}fps, {width}x{height}, {duration:.3f}s"
              f"{' +audio' if audio else ''})")
        return (video_out, None, audio, count, fps, width, height, duration)

    @staticmethod
    def _video_output(path, result, audio, skip_first_frames, max_frames,
                      force_fps, custom_width, custom_height):
        """The `video` output: core's VIDEO type for the same clip.

        Frames untouched (no Force FPS, no resize): a FILE-backed video pointing
        at the source, trimmed to the same window the frames cover. Nothing is
        copied or decoded for it, and downstream savers copy an uncut clip
        without re-encoding (core Save Video, Save Mp4 Pixaroma's fast route).
        The window is in SECONDS at the clip's own rate, which is what the
        frames were counted at when Force FPS is off.

        Frames changed: a FRAME-backed video wrapping the very same tensor and
        audio (no copy), so the wire never disagrees with video_frames.

        None only when this ComfyUI has no video type at all.
        """
        fps = float(result.get("fps") or 0.0)
        changed = (float(force_fps or 0) > 0 or int(custom_width or 0) > 0
                   or int(custom_height or 0) > 0)
        if not changed and fps > 0:
            skip = max(0, int(skip_first_frames or 0))
            cut = skip > 0 or (int(max_frames or 0) > 0
                               and not _is_whole_clip(path, result["frame_count"]))
            # An uncut clip stays untrimmed on purpose: any trim makes savers
            # re-encode, an untrimmed one is copied.
            start = skip / fps if cut else 0.0
            duration = result["frame_count"] / fps if cut else 0.0
            video = make_file_video(path, start, duration)
            if video is not None:
                return video
        return make_components_video(result["frames"], audio, fps)

    @classmethod
    def IS_CHANGED(cls, video, **kwargs):
        # Re-run when the file's bytes could have changed. Widget values are
        # already part of the prompt, so ComfyUI re-runs on those automatically;
        # IS_CHANGED only needs the file signature. Cheaper than hashing content.
        try:
            path = folder_paths.get_annotated_filepath(video)
            st = os.stat(path)
            return f"{st.st_mtime_ns}:{st.st_size}"
        except Exception:
            return float("nan")

    @classmethod
    def VALIDATE_INPUTS(cls, video, **kwargs):
        if not video:
            return "No video selected."
        if not folder_paths.exists_annotated_filepath(video):
            return f"Video not found: {video}"
        return True


NODE_CLASS_MAPPINGS = {"PixaromaLoadVideo": PixaromaLoadVideo}
NODE_DISPLAY_NAME_MAPPINGS = {"PixaromaLoadVideo": "Load Video Pixaroma"}
