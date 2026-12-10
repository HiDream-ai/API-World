"""Locate numerical sampling intervals from observed trajectories and video PTS."""

import math

import numpy as np

from .measure import local_fit, motion_events


def spans(t, valid, minimum_s=.12, minimum_frames=4):
    ids = np.flatnonzero(valid)
    if not len(ids):
        return []
    groups = np.split(ids, np.flatnonzero((np.diff(ids) != 1) | (np.diff(t[ids]) > .15)) + 1)
    return [(int(group[0]), int(group[-1])) for group in groups
            if len(group) >= minimum_frames and t[group[-1]] - t[group[0]] >= minimum_s - 1e-8]


class PhaseWindows:
    def __init__(self, engine):
        self.engine = engine
        self.t = engine.t
        self.family = engine.task.family
        self.end = float(self.t[-1])
        self.motions = {}
        self.vertical = {}

    def pixels(self, obj):
        points = self.engine.pixel.get(obj)
        if points is None:
            return np.full((len(self.t), 2), np.nan)
        points = points.copy()
        status = self.engine.tracks[obj].get('status')
        if status is not None:
            points[np.asarray(status) != 'observed'] = np.nan
        return points

    def width(self, obj):
        return max(1., self.engine.object_width(obj))

    def motion(self, obj, axis=None):
        key = (obj, axis)
        if key not in self.motions:
            points = self.pixels(obj)
            if axis is not None:
                points[:, 1 - axis] = 0.
            events, states, _ = motion_events(self.t, points, self.width(obj), px=points)
            observed = np.flatnonzero(np.isfinite(self.pixels(obj)).all(1))
            bounds = None
            if 'start' in events and len(observed):
                start = max(float(self.t[observed[0]]), events['start'].bracket_s[0])
                stop = events.get('stop')
                end = min(float(self.t[observed[-1]]), stop.bracket_s[-1]) if stop else float(self.t[observed[-1]])
                if end > start:
                    bounds = (start, end)
            self.motions[key] = (bounds, states, events)
        return self.motions[key]

    def descent_and_rebound(self, obj):
        if obj in self.vertical:
            return self.vertical[obj]
        points = self.pixels(obj)[:, 1:2]
        t = self.t
        direction = local_fit(t, points, .19, 1)[:, 1, 0]
        threshold = max(2., self.width(obj) * .08)
        down = spans(t, direction > threshold)
        up = spans(t, direction < -threshold)
        fall = rebound = None
        if down:
            start, stop = down[0]
            if points[stop, 0] - points[start, 0] >= max(3., .10 * self.width(obj)):
                begin = max(0, start - 1)
                finish = stop
                rising = next(((lo, hi) for lo, hi in up if lo > stop and t[lo] - t[stop] <= .35), None)
                ground_y = self.engine.ann.get('layout', {}).get('ground_y')
                world = self.engine.world.get(obj)
                if rising and ground_y is not None and world is not None:
                    first_up, end_up = rising
                    observed_turn = np.flatnonzero(np.isfinite(world[stop:first_up + 1, 1])) + stop
                    if len(observed_turn):
                        contact = int(observed_turn[np.argmax(world[observed_turn, 1])])
                        radius = self.engine.task.widths_m.get(obj, .1) / 2
                        if abs(ground_y - world[contact, 1] - radius) <= max(.05, radius):
                            finish = max(begin + 1, contact - 1)
                            next_down = next(((lo, hi) for lo, hi in down if lo > end_up and t[lo] - t[end_up] <= .35), None)
                            if next_down is not None:
                                rebound = (float(t[contact]), float(t[next_down[1]]))
                fall = (float(t[begin]), float(t[finish]))
        self.vertical[obj] = fall, rebound
        return fall, rebound

    def before_drive(self):
        bounds, states, _ = self.motion('A', 0)
        if bounds is None:
            return None
        still = spans(self.t, (self.t <= bounds[0]) & (states == 0))
        if still:
            start, end = still[-1]
            return float(self.t[start]), float(self.t[end])
        return None

    def first_approach(self):
        bounds, _, _ = self.motion('red', 0)
        red = np.asarray(self.engine.tracks.get('red', {}).get('bbox', []), float)
        blue = np.asarray(self.engine.tracks.get('blue', {}).get('bbox', []), float)
        if bounds is None or red.shape != (len(self.t), 4) or blue.shape != red.shape:
            return None
        visible = np.isfinite(red).all(1) & np.isfinite(blue).all(1)
        approach = (self.t > bounds[0]) & (self.t <= bounds[1])
        if not np.any(visible & approach):
            return None
        x_gap = np.maximum(red[:, 0] - blue[:, 2], blue[:, 0] - red[:, 2])
        y_gap = np.maximum(red[:, 1] - blue[:, 3], blue[:, 1] - red[:, 3])
        near = visible & (x_gap <= 2) & (y_gap <= 2)
        close = np.flatnonzero(near & approach)
        if len(close):
            return bounds[0], float(self.t[max(0, close[0] - 1)])
        return bounds

    def rotation(self, obj):
        values = np.asarray(self.engine.tracks.get(obj, {}).get('rotation_deg', []), float)
        if values.shape != self.t.shape:
            return None
        velocity = local_fit(self.t, values[:, None], .22, 1)[:, 1, 0]
        intervals = spans(self.t, np.abs(velocity) > 6.)
        if intervals:
            return float(self.t[intervals[0][0]]), float(self.t[intervals[-1][1]])
        return None

    def wait_at_node(self):
        _, states, _ = self.motion('target')
        still = spans(self.t, states == 0)
        for first, last in still:
            if np.any(states[:first] == 1) and np.any(states[last + 1:] == 1):
                return float(self.t[first]), float(self.t[last])
        return None

    def carrier_phases(self):
        motion, _, events = self.motion('car', 0)
        ball = self.pixels('ball')
        car = self.pixels('car')
        if motion is None:
            return None, None, None
        before = np.flatnonzero((self.t >= motion[0]) & np.isfinite(ball).all(1) & np.isfinite(car).all(1))
        if len(before) < 8:
            return None, None, None
        relative_y = ball[:, 1] - car[:, 1]
        baseline = float(np.median(relative_y[before[:5]]))
        separation = relative_y - baseline > max(3., .2 * self.width('ball'))
        released = spans(self.t, separation & (self.t >= self.t[before[4]]), minimum_s=.07, minimum_frames=3)
        departure = float(self.t[released[0][0]]) if released else None
        carry = (motion[0], departure or motion[1])
        if departure is None:
            return carry, None, None
        release_index = int(np.searchsorted(self.t, departure))
        fall, _ = self.descent_and_rebound('ball')
        flight = (float(self.t[max(0, release_index - 1)]), fall[1]) if fall and fall[1] > departure else None
        # Require a stable, observed speed directly before separation for the
        # velocity comparison, and leave other carrying measurements available.
        speed = local_fit(self.t, car[:, :1], .3, 1)[:, 1, 0]
        nearby = np.flatnonzero((self.t >= max(motion[0], departure - .3)) & (self.t < departure) & np.isfinite(speed))
        steady = None
        if len(nearby) >= 4:
            median = float(np.median(speed[nearby]))
            brake = events.get('brake')
            if abs(median) >= 2 and np.max(np.abs(speed[nearby] - median)) <= max(3., .25 * abs(median)):
                if brake is None or brake.bracket_s[0] > self.t[nearby[-1]]:
                    steady = float(self.t[nearby[0]]), float(self.t[nearby[-1]])
        return carry, flight, steady

    def rule_change_window(self, motion):
        # Position continuity is evaluated at the task's defined switch time.
        # The short interval retains the neighboring original PTS uncertainty.
        if motion is None or not (motion[0] + .12 < 2. < motion[1] - .12):
            return None
        index = int(np.searchsorted(self.t, 2.))
        if 0 < index < len(self.t):
            return float(self.t[index - 1]), float(self.t[index])
        return None

    def infer(self, spec):
        family, obj, text = self.family, spec['object'], spec['description']
        if family in {'PF02', 'CP01', 'CP04'} and ('unsupported descent' in text or 'first rebound' in text):
            fall, rebound = self.descent_and_rebound(obj)
            return (rebound, 'first_near_floor_reversal_and_apex') if 'first rebound' in text else (fall, 'first_observed_downward_trajectory')
        if family == 'CR03':
            return self.before_drive(), 'settled_positions_before_red_motion'
        if family == 'CR04':
            motion, _, _ = self.motion('car1', 0)
            return (None if motion is None else (motion[0], self.end)), 'from_leading_car_departure'
        if family == 'CR05':
            return self.first_approach(), 'red_track_before_visible_contact_or_stop'
        if family in {'SU04', 'SU06'}:
            return self.motion('target')[0], 'target_passage_motion'
        if family == 'SU05':
            return self.rotation('reference'), 'reference_orientation_change'
        if family == 'PL03':
            wait = self.wait_at_node()
            if 'stopped wait' in text or wait is None:
                return wait, 'interior_stationary_interval_of_target'
            return (wait[1], self.end), 'trajectory_after_wait_node_departure'
        if family == 'PF09':
            carry, flight, steady = self.carrier_phases()
            if 'still supported' in text:
                return carry, 'ball_relative_to_car_before_separation'
            if 'clear free flight' in text:
                return flight, 'ball_departure_and_downward_trajectory'
            if 'steady' in text or 'constant-speed carrying phase' in text:
                return steady, 'observed_car_speed_plateau_before_separation'
            return self.motion('car', 0)[0], 'car_motion_interval'
        if family == 'PF08':
            motion, states, _ = self.motion('target')
            if 'raised stationary pose' in text and motion is not None:
                still = spans(self.t, (self.t < motion[0]) & (states == 0), minimum_s=.08, minimum_frames=3)
                return ((float(self.t[still[-1][0]]), float(self.t[still[-1][1]])) if still else None), 'last_stationary_pose_before_bob_motion'
            return motion, 'observed_bob_motion_interval'
        motion, _, _ = self.motion(obj, self.engine.axis(obj))
        if family == 'CP03' and motion is not None:
            if text.startswith('the coarse transition'):
                return self.rule_change_window(motion), 'task_clock_switch_with_observed_motion'
            lo, hi = motion
            interval = (lo, min(hi, 2.)) if '1–2' in text else (max(lo, 2.), min(hi, 3.))
            return interval, 'observed_motion_split_at_task_clock'
        return motion, 'observed_motion_from_first_departure_to_stop'


def resolve_windows(engine, archived):
    resolver = PhaseWindows(engine)
    windows = dict(archived)
    for key, spec in engine.task.numeric_windows.items():
        if windows.get(key, {}).get('range_s') is not None:
            continue
        interval, method = resolver.infer(spec)
        if interval is not None and all(math.isfinite(float(t)) for t in interval):
            start, end = max(0., float(interval[0])), min(resolver.end, float(interval[1]))
            if end > start:
                windows[key] = {'range_s': [start, end], 'source': 'trajectory', 'reason': method}
                continue
        windows[key] = {'range_s': None, 'source': 'trajectory', 'reason': 'No supported interval: ' + method}
    return windows
