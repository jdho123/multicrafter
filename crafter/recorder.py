import datetime
import json
import pathlib

import imageio
import numpy as np


class Recorder:

  def __init__(
      self, env, directory, save_stats=True, save_video=True,
      save_episode=True, video_size=(512, 512)):
    if directory and save_stats:
      env = StatsRecorder(env, directory)
    if directory and save_video:
      env = VideoRecorder(env, directory, video_size)
    if directory and save_episode:
      env = EpisodeRecorder(env, directory)
    self._env = env

  def __getattr__(self, name):
    if name.startswith('__'):
      raise AttributeError(name)
    return getattr(self._env, name)


class StatsRecorder:

  def __init__(self, env, directory):
    self._env = env
    self._directory = pathlib.Path(directory).expanduser()
    self._directory.mkdir(exist_ok=True, parents=True)
    self._file = (self._directory / 'stats.jsonl').open('a')
    self._length = None
    self._reward = None
    self._unlocked = None
    self._stats = None

  def __getattr__(self, name):
    if name.startswith('__'):
      raise AttributeError(name)
    return getattr(self._env, name)

  def reset(self):
    obs = self._env.reset()
    self._length = 0
    self._reward = 0
    self._unlocked = None
    self._stats = None
    return obs

  def step(self, action):
    obs, reward, done, info = self._env.step(action)
    self._length += 1
    self._reward += info['reward']
    if done:
      self._stats = {'length': self._length, 'reward': round(self._reward, 1)}
      for key, value in info['achievements'].items():
        self._stats[f'achievement_{key}'] = value
      self._save()
    return obs, reward, done, info

  def _save(self):
    self._file.write(json.dumps(self._stats) + '\n')
    self._file.flush()


class VideoRecorder:

  def __init__(self, env, directory, size=(512, 512)):
    if not hasattr(env, 'episode_name'):
      env = EpisodeName(env)
    self._env = env
    self._directory = pathlib.Path(directory).expanduser()
    self._directory.mkdir(exist_ok=True, parents=True)
    self._size = size
    self._frames = None

  def __getattr__(self, name):
    if name.startswith('__'):
      raise AttributeError(name)
    return getattr(self._env, name)

  def reset(self):
    obs = self._env.reset()
    self._frames = [self._env.render(self._size)]
    return obs

  def step(self, action):
    obs, reward, done, info = self._env.step(action)
    self._frames.append(self._env.render(self._size))
    if done:
      self._save()
    return obs, reward, done, info

  def _save(self):
    filename = str(self._directory / (self._env.episode_name + '.mp4'))
    imageio.mimsave(filename, self._frames)


class EpisodeRecorder:

  def __init__(self, env, directory):
    if not hasattr(env, 'episode_name'):
      env = EpisodeName(env)
    self._env = env
    self._directory = pathlib.Path(directory).expanduser()
    self._directory.mkdir(exist_ok=True, parents=True)
    self._episode = None

  def __getattr__(self, name):
    if name.startswith('__'):
      raise AttributeError(name)
    return getattr(self._env, name)

  def reset(self):
    obs = self._env.reset()
    self._episode = [{'image': obs}]
    return obs

  def step(self, action):
    # Transitions are defined from the environment perspective, meaning that a
    # transition contains the action and the resulting reward and next
    # observation produced by the environment in response to said action.
    obs, reward, done, info = self._env.step(action)
    transition = {
        'action': action, 'image': obs, 'reward': reward, 'done': done,
    }
    for key, value in info.items():
      if key in ('inventory', 'achievements'):
        continue
      transition[key] = value
    for key, value in info['achievements'].items():
      transition[f'achievement_{key}'] = value
    for key, value in info['inventory'].items():
      transition[f'ainventory_{key}'] = value
    self._episode.append(transition)
    if done:
      self._save()
    return obs, reward, done, info

  def _save(self):
    filename = str(self._directory / (self._env.episode_name + '.npz'))
    # Fill in zeros for keys missing at the first time step.
    for key, value in self._episode[1].items():
      if key not in self._episode[0]:
        self._episode[0][key] = np.zeros_like(value)
    episode = {
        k: np.array([step[k] for step in self._episode])
        for k in self._episode[0]}
    np.savez_compressed(filename, **episode)


class EpisodeName:

  def __init__(self, env):
    self._env = env
    self._timestamp = None
    self._unlocked = None
    self._length = None

  def __getattr__(self, name):
    if name.startswith('__'):
      raise AttributeError(name)
    return getattr(self._env, name)

  def reset(self):
    obs = self._env.reset()
    self._timestamp = None
    self._unlocked = None
    self._length = 0
    return obs

  def step(self, action):
    obs, reward, done, info = self._env.step(action)
    self._length += 1
    if done:
      self._timestamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
      self._unlocked = sum(int(v >= 1) for v in info['achievements'].values())
    return obs, reward, done, info

  @property
  def episode_name(self):
    return f'{self._timestamp}-ach{self._unlocked}-len{self._length}'


class MultiRecorder:

  """Records statistics and videos of the multi-agent environment.

  Statistics are written as one line per agent and episode to stats.jsonl.
  Videos show the global view of the world and optionally the local view of
  each agent.
  """

  def __init__(
      self, env, directory, save_stats=True, save_video=True,
      video_size=(512, 512), agent_videos=False, agent_size=(256, 256)):
    self._env = env
    self._directory = directory and pathlib.Path(directory).expanduser()
    if self._directory:
      self._directory.mkdir(exist_ok=True, parents=True)
    self._save_stats = bool(directory and save_stats)
    self._save_video = bool(directory and save_video)
    self._video_size = video_size
    self._agent_videos = agent_videos
    self._agent_size = agent_size
    self._length = None
    self._reward = None
    self._achievements = None
    self._frames = None
    self._agent_frames = None
    self._episode = 0

  def __getattr__(self, name):
    if name.startswith('__'):
      raise AttributeError(name)
    return getattr(self._env, name)

  def reset(self):
    obs = self._env.reset()
    self._episode += 1
    self._length = {agent: 0 for agent in self._env.agents}
    self._reward = {agent: 0.0 for agent in self._env.agents}
    self._achievements = {}
    self._frames = []
    self._agent_frames = {agent: [] for agent in self._env.agents}
    self._record_frames(obs)
    return obs

  def step(self, actions):
    obs, rewards, terminated, truncated, infos = self._env.step(actions)
    for agent, info in infos.items():
      self._length[agent] += 1
      self._reward[agent] += info['reward']
      self._achievements[agent] = info['achievements']
    self._record_frames(obs)
    if not self._env.agents:
      self._save()
    return obs, rewards, terminated, truncated, infos

  def _record_frames(self, obs):
    if not self._save_video:
      return
    self._frames.append(self._env.render(self._video_size))
    if self._agent_videos:
      for agent in obs:
        self._agent_frames[agent].append(
            self._env.render_agent(agent, self._agent_size))

  def _save(self):
    timestamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
    length = max(self._length.values())
    name = f'{timestamp}-ep{self._episode}-len{length}'
    if self._save_stats:
      with (self._directory / 'stats.jsonl').open('a') as f:
        for agent in self._length:
          stats = {
              'episode': name, 'agent': agent,
              'length': self._length[agent],
              'reward': round(self._reward[agent], 1)}
          for key, value in self._achievements.get(agent, {}).items():
            stats[f'achievement_{key}'] = value
          f.write(json.dumps(stats) + '\n')
    if self._save_video:
      imageio.mimsave(str(self._directory / f'{name}.mp4'), self._frames)
      for agent, frames in self._agent_frames.items():
        if frames:
          filename = str(self._directory / f'{name}-{agent}.mp4')
          imageio.mimsave(filename, frames)
