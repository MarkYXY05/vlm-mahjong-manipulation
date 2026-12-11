"""Lossless episode evidence and dual-camera review for native LIBERO runs.

Each frame is flushed independently under a pending directory. Finalization
atomically publishes the whole attempt, including errors and partial episodes.
The MP4 is a review derivative; exact RGB, commands, inputs and states are NPZs.
"""
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, BaseException):
        return '{}: {}'.format(type(value).__name__, value)
    return value


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf8') as stream:
        json.dump(_jsonable(value), stream, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(str(temporary), str(path))


def _write_npz(path, arrays):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(str(temporary), str(path))


def _flatten(value, prefix, arrays):
    """Keep numeric/string arrays pickle-free; JSON retains the tree structure."""
    if isinstance(value, dict):
        return {str(k): _flatten(v, prefix+'/'+str(k), arrays) for k, v in value.items()}
    if isinstance(value, np.ndarray) or isinstance(value, (tuple, list)):
        try:
            array = np.asarray(value)
        except (ValueError, TypeError):
            array = np.asarray([], dtype=object)
        if array.dtype.kind != 'O':
            arrays[prefix] = array.copy()
            return {'npz_key': prefix, 'shape': list(array.shape), 'dtype': str(array.dtype)}
        return [_flatten(v, prefix+'/'+str(i), arrays) for i, v in enumerate(value)]
    return _jsonable(value)


def _state_array(state):
    if hasattr(state, 'flatten'):
        state = state.flatten()
    result = np.asarray(state)
    if result.dtype.kind not in 'fiu' or result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError('sim_state must be a finite flattened numeric simulator state')
    return result.copy()


def _ffmpeg():
    configured = os.environ.get('FFMPEG_BINARY') or os.environ.get('IMAGEIO_FFMPEG_EXE')
    executable = configured or shutil.which('ffmpeg')
    if executable:
        return executable
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError('No FFmpeg executable is available; raw evidence is retained')


class EpisodeRecord:
    def __init__(self, root, attempt_id, meta):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', str(attempt_id)):
            raise ValueError('attempt_id must be a single portable filename component')
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.attempt_id = str(attempt_id)
        self.path = self.root / self.attempt_id
        self.pending = self.root / ('.' + self.attempt_id + '.pending')
        if self.path.exists():
            raise FileExistsError(str(self.path))
        self.pending.mkdir()
        (self.pending/'frames').mkdir()
        (self.pending/'decisions').mkdir()
        self.meta = _jsonable(meta)
        self.frames = []
        self.decisions = []
        self.finished = False
        self.last_time = None
        _write_json(self.pending/'meta.json', dict(attempt_id=self.attempt_id, metadata=self.meta,
                    created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), status='RUNNING'))

    def _check_time(self, value):
        if self.finished:
            raise RuntimeError('Attempt is already finalized')
        t = float(value)
        if not np.isfinite(t) or t < 0 or (self.last_time is not None and t < self.last_time - 1e-9):
            raise ValueError('Elapsed simulator time must be finite and nondecreasing')
        return t

    def frame(self, obs, action, phase, sim_seconds, physical, sim_state, policy_obs=None):
        """Record the observed state after ``action``; reset frames use action=None."""
        t = self._check_time(sim_seconds)
        index = len(self.frames)
        command = np.zeros(7, dtype=np.float64) if action is None else np.array(action, copy=True)
        if command.shape != (7,) or not np.isfinite(command).all():
            raise ValueError('Expected a finite seven-dimensional native command')
        arrays = dict(action=command, action_valid=np.asarray(action is not None), sim_state=_state_array(sim_state))
        info = dict(index=index, sim_seconds=t, phase=str(phase), action_valid=action is not None,
                    obs=_flatten(obs, 'obs', arrays), physical=_flatten(physical, 'physical', arrays))
        if policy_obs is not None:
            info['policy_obs'] = _flatten(policy_obs, 'policy_obs', arrays)
        name = '{:06d}'.format(index)
        _write_npz(self.pending/'frames'/(name+'.npz'), arrays)
        _write_json(self.pending/'frames'/(name+'.json'), info)
        self.frames.append(dict(index=index, sim_seconds=t, phase=str(phase),
                                file='frames/'+name+'.npz', metadata_file='frames/'+name+'.json',
                                action=command.copy(), action_valid=action is not None,
                                physical=_jsonable(physical)))
        self.last_time = t
        return index

    def decision(self, policy_obs, action_chunk, noise=None, seed=None, sim_state=None,
                 sim_seconds=None, metadata=None):
        """Save exact inputs passed to the actor and its full untruncated response."""
        t = self._check_time(self.last_time if sim_seconds is None and self.last_time is not None
                             else (0. if sim_seconds is None else sim_seconds))
        chunk = np.asarray(action_chunk)
        if chunk.ndim != 2 or chunk.shape[1] != 7 or not np.isfinite(chunk).all():
            raise ValueError('action_chunk must contain finite native seven-dimensional commands')
        state = np.asarray(policy_obs['observation/state'])
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError('Expected the exact eight-dimensional model state')
        for key in ('observation/image', 'observation/wrist_image'):
            rgb = np.asarray(policy_obs[key])
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise ValueError('Policy RGB must be the actual uint8 HWC model input')
        arrays = {'action_chunk': chunk.copy()}
        if noise is not None:
            noise = np.asarray(noise)
            if noise.shape != (chunk.shape[0], 32) or not np.isfinite(noise).all():
                raise ValueError('Flow noise must have shape (action horizon, 32)')
            arrays['noise'] = noise.copy()
        if sim_state is not None:
            arrays['sim_state'] = _state_array(sim_state)
        index = len(self.decisions)
        info = dict(index=index, sim_seconds=t, frame_index=len(self.frames)-1,
                    seed=None if seed is None else int(seed), policy_obs=_flatten(policy_obs, 'policy_obs', arrays),
                    metadata=_flatten(metadata or {}, 'metadata', arrays))
        name = '{:06d}'.format(index)
        _write_npz(self.pending/'decisions'/(name+'.npz'), arrays)
        _write_json(self.pending/'decisions'/(name+'.json'), info)
        self.decisions.append(dict(index=index, sim_seconds=t, seed=info['seed'],
                                   file='decisions/'+name+'.npz', metadata_file='decisions/'+name+'.json'))
        self.last_time = t
        return index

    def _movie(self):
        from PIL import Image, ImageDraw, ImageFont
        executable = _ffmpeg()
        fps = float(self.meta.get('video_fps', 20))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError('video_fps must be positive')
        width, height, view = 1024, 656, 512
        try:
            font = ImageFont.truetype('DejaVuSans.ttf', 19)
        except OSError:
            try:
                font = ImageFont.load_default(size=19)
            except TypeError:
                font = ImageFont.load_default()
        output = self.pending/'review.mp4'
        log_path = self.pending/'video_encode.log'
        frame_index = []
        with log_path.open('wb') as log:
            process = subprocess.Popen([executable, '-hide_banner', '-loglevel', 'error', '-y',
                '-f','rawvideo','-pixel_format','rgb24','-video_size','{}x{}'.format(width,height),
                '-framerate',str(fps),'-i','-','-an','-c:v','libx264','-preset','veryfast',
                '-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
            try:
                for i, item in enumerate(self.frames):
                    canvas = Image.new('RGB', (width,height), (18,23,31))
                    with np.load(self.pending/item['file'], allow_pickle=False) as saved:
                        for column, key in enumerate(('obs/agentview_image','obs/robot0_eye_in_hand_image')):
                            rgb = saved[key]
                            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                                raise ValueError('Native camera frame must be uint8 HWC RGB')
                            if self.meta.get('display_rotate_180', True):
                                rgb = rgb[::-1,::-1]
                            picture = Image.fromarray(rgb)
                            scale = min(view/picture.width, view/picture.height)
                            dimensions = (max(1,round(picture.width*scale)),max(1,round(picture.height*scale)))
                            picture = picture.resize(dimensions, Image.Resampling.BILINEAR if hasattr(Image,'Resampling') else Image.BILINEAR)
                            canvas.paste(picture, (column*view+(view-picture.width)//2, 32+(view-picture.height)//2))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((12,5),'Agent view',font=font,fill=(245,245,245))
                    draw.text((view+12,5),'Wrist view',font=font,fill=(245,245,245))
                    lines = [self.attempt_id[:85],
                             'Video {:.2f} s | Sim {:.3f} s | Frame {} | {}'.format(i/fps,item['sim_seconds'],i,item['phase']),
                             'Applied gripper: {} | Official success: {}'.format(
                                 '{:+.3f}'.format(float(item['action'][-1])) if item['action_valid'] else 'none (reset)',
                                 item['physical'].get('official_success','n/a'))]
                    flags = item['physical'].get('stage_flags', {})
                    if flags:
                        lines.append('Observed: ' + ', '.join(k for k,v in flags.items() if v))
                    for line_number, line in enumerate(lines):
                        draw.text((12,550+24*line_number),line[:108],font=font,fill=(235,240,245))
                    process.stdin.write(np.asarray(canvas).tobytes())
                    frame_index.append(dict(video_frame=i,video_seconds=i/fps,sim_seconds=item['sim_seconds'],
                                            source=item['file'],phase=item['phase']))
                    if i in {0, len(self.frames)//2, len(self.frames)-1}:
                        canvas.save(self.pending/('review_{:06d}.png'.format(i)))
            finally:
                process.stdin.close()
                code = process.wait()
            if code:
                raise RuntimeError('FFmpeg encoding failed; see video_encode.log')
        decoded = subprocess.run([executable,'-hide_banner','-loglevel','error','-i',str(output),
                                  '-map','0:v:0','-f','null','-','-progress','pipe:1','-nostats'],
                                 stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True)
        counts = [int(v) for v in re.findall(r'^frame=(\d+)$',decoded.stdout,re.MULTILINE)]
        if decoded.returncode or not counts or max(counts) != len(self.frames):
            raise RuntimeError('MP4 full decode did not reproduce every recorded frame: '+decoded.stderr[:300])
        receipt = dict(file='review.mp4',frame_count=len(self.frames),decoded_frames=max(counts),fps=fps,
                       video_duration_seconds=len(self.frames)/fps,first_sim_seconds=self.frames[0]['sim_seconds'],
                       last_sim_seconds=self.frames[-1]['sim_seconds'],display_rotate_180=self.meta.get('display_rotate_180',True),
                       raw_images_unchanged=True)
        _write_json(self.pending/'video_index.json',dict(video=receipt,frames=frame_index))
        return receipt

    def finalize(self, result, status, error=None):
        """Publish even an interrupted attempt. No-frame/encoding failures are ERROR."""
        if self.finished:
            raise RuntimeError('Attempt is already finalized')
        requested_status = str(status)
        errors = [] if error is None else [str(error)]
        video = None
        if self.frames:
            states = []
            for item in self.frames:
                with np.load(self.pending/item['file'],allow_pickle=False) as saved:
                    states.append(saved['sim_state'].copy())
            trajectory = dict(sim_seconds=np.array([f['sim_seconds'] for f in self.frames]),
                              phase=np.array([f['phase'] for f in self.frames]),
                              actions=np.stack([f['action'] for f in self.frames]),
                              action_valid=np.array([f['action_valid'] for f in self.frames]),
                              frame_files=np.array([f['file'] for f in self.frames]))
            if len({s.shape for s in states}) == 1:
                trajectory['sim_state'] = np.stack(states)
            _write_npz(self.pending/'trajectory.npz',trajectory)
            try:
                video = self._movie()
            except Exception as exc:
                errors.append('{}: {}'.format(type(exc).__name__,exc))
                status = 'ERROR'
                movie = self.pending/'review.mp4'
                if movie.exists():
                    movie.rename(self.pending/'review_incomplete.mp4')
        else:
            errors.append('No frames were recorded; no review video was created')
            status = 'ERROR'
        _write_json(self.pending/'frames.json',self.frames)
        _write_json(self.pending/'decisions.json',self.decisions)
        record = dict(attempt_id=self.attempt_id,status=str(status),requested_status=requested_status,
                      result=_jsonable(result),errors=errors,frame_count=len(self.frames),decision_count=len(self.decisions),
                      video=video,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        _write_json(self.pending/'result.json',record)
        meta_record = json.loads((self.pending/'meta.json').read_text(encoding='utf8'))
        meta_record.update(status=str(status), completed_utc=record['completed_utc'])
        _write_json(self.pending/'meta.json',meta_record)
        (self.pending/'REVIEW.md').write_text(
            '# Episode review\n\nAttempt: `{}`. Status: **{}**.\n\n'.format(self.attempt_id,status)+
            ('[Dual-view video](review.mp4). [Exact frame timing](video_index.json).\n\n' if video else 'No verified video is available; inspect the recorded error and raw frames.\n\n')+
            'Video and elapsed simulation times are displayed separately. Reset and settling frames are retained. '
            'The display rotates native cameras by 180 degrees by default; lossless frame NPZs retain the original RGB. '
            'Commands belong to the step ending at each frame; reset has action_valid=false. '
            'Decision NPZs retain exact queried RGB, 8D state, prompt, full action chunk and supplied noise. '
            'Official success is separate from contact-based stages and any post-official diagnostic motion.\n',encoding='utf8')
        if self.path.exists():
            raise FileExistsError(str(self.path))
        os.rename(str(self.pending),str(self.path))
        self.finished = True
        return self.path


def aggregate_review(root, output_dir=None):
    """Build a portable attempt index, including errors and pending attempts."""
    root = Path(root)
    output = Path(output_dir) if output_dir is not None else root/'review'
    output.mkdir(parents=True,exist_ok=True)
    attempts = []
    for path in sorted(root.iterdir()):
        if not path.is_dir() or path == output:
            continue
        result_file = path/'result.json'
        if result_file.exists():
            item = json.loads(result_file.read_text(encoding='utf8'))
            item['directory'] = os.path.relpath(str(path),str(output))
            attempts.append(item)
        elif path.name.startswith('.') and path.name.endswith('.pending'):
            attempts.append(dict(attempt_id=path.name[1:-8],status='INCOMPLETE',
                                 directory=os.path.relpath(str(path),str(output)),video=None))
    index = output/'index.json'
    _write_json(index,dict(attempts=attempts))
    lines = ['# Episode review index','','All attempts are listed, including failures and incomplete recordings.','',
             '| Attempt | Status | Video | Raw result |','|---|---|---|---|']
    for item in attempts:
        relative = item['directory']
        video = '[watch]({}/review.mp4)'.format(relative) if item.get('video') else 'unavailable'
        result = '[result]({}/result.json)'.format(relative) if item['status'] != 'INCOMPLETE' else 'pending'
        lines.append('| {} | {} | {} | {} |'.format(item['attempt_id'],item['status'],video,result))
    guide = output/'REVIEW.md'
    guide.write_text('\n'.join(lines)+'\n',encoding='utf8')
    return dict(index=str(index),guide=str(guide))
