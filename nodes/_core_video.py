"""ComfyUI core's VIDEO type, made and saved the way core's own nodes do it.

Two jobs, both about NOT turning a video into a float32 frame batch when that
is not needed:

* save_core_video(): Save Mp4 Pixaroma hands a file-backed VIDEO (core's
  VideoFromFile - Load Video, Video Slice, our own Load Video's `video` output)
  to core's own `save_to`. That is exactly what core's Save Video does, so it is
  exactly as fast:
    - untouched clip -> the packets are copied into a new mp4, nothing is
      decoded or encoded (a fraction of a second, no quality loss);
    - trimmed / cropped clip -> core decodes and encodes ONE FRAME AT A TIME,
      so memory does not grow with the length of the clip.
  The old route (get_components() -> whole clip as float32 in RAM -> ffmpeg)
  stays as the fallback for everything this cannot do.

* make_file_video() / make_components_video(): Load Video Pixaroma's `video`
  output. A file-backed video when the frames are the file's own frames (only
  trimmed), so everything downstream stays cheap; a frame-backed one when Force
  FPS or Custom width/height changed the frames, so the wire carries exactly
  what video_frames carries.

Every name is looked up through _comfy_api_compat (pinned API first, `latest`
last), then the two older module routes. Nothing is imported at module level,
so this file can never stop the pack loading; every function degrades to None /
False and the caller keeps its old behaviour.
"""
from __future__ import annotations

from fractions import Fraction

from ._comfy_api_compat import api_attr, api_attrs

# The two older routes to the same classes, tried after the pinned API and
# `latest` (same list First Last Frame Pixaroma uses).
_OLD_VIDEO_MODULES = ("comfy_api.input_impl", "comfy_api.latest._input_impl.video_types")
_OLD_UTIL_MODULES = ("comfy_api.util", "comfy_api.util.video_types",
                     "comfy_api.latest._util.video_types")


def _first(path_new, name_old, old_modules):
    obj = api_attr(path_new)
    if obj is None:
        obj = api_attr(name_old, old_modules)
    return obj


def video_from_file_classes():
    """Every VideoFromFile class this ComfyUI has (they are normally one and
    the same class). Empty tuple = none found."""
    found = []
    for cls in api_attrs("InputImpl.VideoFromFile") + api_attrs("VideoFromFile", _OLD_VIDEO_MODULES):
        if isinstance(cls, type) and cls not in found:
            found.append(cls)
    return tuple(found)


def is_file_video(video):
    """True when `video` is core's file-backed VideoFromFile.

    Only that class gets the fast save: its save_to copies or streams the file.
    A frame-backed VideoFromComponents would be encoded by core's PyAV encoder
    from the tensors, which MEASURED slower than our own ffmpeg pipe (~20 s
    against ~14 s on a 25 s 1080p clip), so it keeps the old route.
    """
    classes = video_from_file_classes()
    return bool(classes) and isinstance(video, classes) and hasattr(video, "save_to")


def save_core_video(video, out_path, metadata=None):
    """Save a file-backed VIDEO to `out_path` as an mp4, exactly as core's Save
    Video does (format mp4, codec auto: copy when possible, frame-by-frame
    re-encode when trimmed or cropped). Raises on failure; the caller falls back.

    `metadata` is the tag map from build_video_meta_tags: its values are already
    JSON strings, which core writes as-is, so the workflow reads back the same
    way it does from core's own Save Video.
    """
    container_cls = _first("Types.VideoContainer", "VideoContainer", _OLD_UTIL_MODULES)
    codec_cls = _first("Types.VideoCodec", "VideoCodec", _OLD_UTIL_MODULES)
    if container_cls is None or codec_cls is None:
        raise RuntimeError("this ComfyUI has no VideoContainer / VideoCodec types")
    video.save_to(
        out_path,
        format=container_cls.MP4,
        codec=codec_cls.AUTO,
        metadata=metadata or None,
    )


def video_dimensions(video):
    """(width, height) of a VIDEO without decoding it, or None."""
    try:
        w, h = video.get_dimensions()
        return int(w), int(h)
    except Exception:
        return None


def make_file_video(path, start_time=0.0, duration=0.0):
    """A core VideoFromFile for `path`, trimmed to [start_time, +duration) when
    either is non-zero. None if this ComfyUI cannot make one.

    Leave both at 0 for an untouched clip: any trim makes core re-encode on
    save, while an untrimmed one is copied without touching a frame.
    """
    cls = _first("InputImpl.VideoFromFile", "VideoFromFile", _OLD_VIDEO_MODULES)
    if cls is None:
        return None
    start_time = max(0.0, float(start_time or 0.0))
    duration = max(0.0, float(duration or 0.0))
    try:
        if start_time or duration:
            return cls(path, start_time=start_time, duration=duration)
        return cls(path)
    except TypeError:
        # An older ComfyUI whose VideoFromFile has no trim: only an untrimmed
        # clip can be represented honestly, a trimmed one goes the frames way.
        if start_time or duration:
            return None
        try:
            return cls(path)
        except Exception:
            return None
    except Exception:
        return None


def make_components_video(frames, audio, fps):
    """A core VideoFromComponents carrying exactly these frames + audio. None if
    this ComfyUI cannot make one. Costs nothing: it wraps the tensor, it does
    not copy or encode it."""
    impl = _first("InputImpl.VideoFromComponents", "VideoFromComponents", _OLD_VIDEO_MODULES)
    comps = _first("Types.VideoComponents", "VideoComponents", _OLD_UTIL_MODULES)
    if impl is None or comps is None or frames is None:
        return None
    try:
        rate = Fraction(float(fps)).limit_denominator(100000) if fps and fps > 0 else Fraction(24)
        return impl(comps(images=frames, audio=audio, frame_rate=rate))
    except Exception:
        return None
