import argparse
import pathlib
import time

import numpy as np

import crafter


def main():
  boolean = lambda x: bool(['False', 'True'].index(x))
  parser = argparse.ArgumentParser()
  parser.add_argument('--agents', type=int, default=4)
  parser.add_argument('--seed', type=int, default=None)
  parser.add_argument('--area', nargs=2, type=int, default=(64, 64))
  parser.add_argument('--length', type=int, default=10000)
  parser.add_argument('--spawn', type=str, default='cluster', choices=[
      'cluster', 'scattered'])
  parser.add_argument('--give', type=boolean, default=False)
  parser.add_argument('--friendly_fire', type=boolean, default=False)
  parser.add_argument('--record', type=pathlib.Path, default=None)
  parser.add_argument('--episodes', type=int, default=1)
  parser.add_argument('--gui', type=boolean, default=False)
  parser.add_argument('--window', type=int, nargs=2, default=(1000, 600))
  parser.add_argument('--fps', type=int, default=10)
  args = parser.parse_args()

  random = np.random.RandomState(args.seed)
  env = crafter.MultiEnv(
      n_agents=args.agents, area=args.area, length=args.length,
      seed=args.seed, spawn=args.spawn, give=args.give,
      friendly_fire=args.friendly_fire)
  env = crafter.MultiRecorder(env, args.record)
  viewer = Viewer(env, args.window, args.fps) if args.gui else None

  for _ in range(args.episodes):
    start = time.time()
    env.reset()
    print('')
    print(f'Reset time: {1000*(time.time()-start):.2f}ms')
    start = time.time()
    deaths = []
    while env.agents:
      actions = {
          agent: random.randint(0, env.action_space.n)
          for agent in env.agents}
      _, _, terminated, _, _ = env.step(actions)
      deaths += [
          (env._step, agent) for agent, dead in terminated.items() if dead]
      if viewer and not viewer.update():
        return
    duration = time.time() - start
    step = env._step
    print(f'Step time: {1000*duration/step:.2f}ms ({int(step/duration)} FPS)')
    print('Episode length:', step)
    for step, agent in deaths:
      print(f'  {agent} died at step {step}')


class Viewer:

  """Shows the world from above next to the view of one agent. Press the
  number keys to follow a different agent and escape to quit."""

  def __init__(self, env, window, fps):
    try:
      import pygame
    except ImportError:
      print('Please install the pygame package to use the GUI.')
      raise
    self._pygame = pygame
    self._env = env
    self._window = window
    self._fps = fps
    self._focus = 0
    pygame.init()
    self._screen = pygame.display.set_mode(window)
    self._clock = pygame.time.Clock()

  def update(self):
    pygame = self._pygame
    for event in pygame.event.get():
      if event.type == pygame.QUIT:
        return False
      if event.type == pygame.KEYDOWN:
        if event.key == pygame.K_ESCAPE:
          return False
        if pygame.K_1 <= event.key <= pygame.K_9:
          self._focus = event.key - pygame.K_1
    width, height = self._window
    side = min(height, width - height)
    self._screen.fill((0, 0, 0))
    self._draw(self._env.render((height, height)), (0, 0))
    agents = self._env.possible_agents
    agent = agents[min(self._focus, len(agents) - 1)]
    if agent in self._env.agents:
      self._draw(self._env.render_agent(agent, (side, side)), (height, 0))
    pygame.display.set_caption(f'Step {self._env._step}, following {agent}')
    pygame.display.flip()
    self._clock.tick(self._fps)
    return True

  def _draw(self, image, pos):
    surface = self._pygame.surfarray.make_surface(image.transpose((1, 0, 2)))
    self._screen.blit(surface, pos)


if __name__ == '__main__':
  main()
