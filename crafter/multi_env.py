import numpy as np

from . import constants
from . import engine
from . import env
from . import objects
from . import worldgen


TINTS = [
    (255, 64, 64), (64, 128, 255), (255, 224, 64), (192, 64, 255),
    (255, 160, 32), (64, 255, 224), (255, 96, 192), (255, 255, 255),
]

# Items that players can hand to the player they are facing.
GIVE_ITEMS = [
    name for name in constants.items if name not in ('health', 'energy')]


class MultiEnv(env.Env):

  """Multiple players acting simultaneously in one shared world.

  The interface follows the parallel API of PettingZoo without depending on
  it. Agents are named agent_0, agent_1, and so on. All dictionaries returned
  by step() contain the agents that were alive before the step. An agent that
  dies is terminated and removed from the world at the end of the step. The
  episode is over once env.agents is empty.

  The events entry of each info lists what happened to the agent during the
  step in order: damage with its source (zombie, arrow, lava, hunger, thirst,
  fatigue, or the agent that hit it), items received from other agents, and
  achievements with how often they were achieved.

  With give=True, the action space is extended by give_<item> actions that
  hand one unit of an item to the player being faced. With friendly_fire=True,
  the do action damages the player being faced.
  """

  def __init__(
      self, n_agents=2, area=(64, 64), view=(9, 9), size=(64, 64),
      reward=True, length=10000, seed=None, spawn='cluster', give=False,
      friendly_fire=False):
    super().__init__(area, view, size, reward, length, seed)
    assert n_agents >= 1, n_agents
    assert spawn in ('cluster', 'scattered'), spawn
    self._n_agents = n_agents
    self._spawn = spawn
    self._friendly_fire = friendly_fire
    self._actions = list(constants.actions)
    if give:
      self._actions += [f'give_{name}' for name in GIVE_ITEMS]
    self._global_view = engine.GlobalView(self._world, self._textures)
    self.possible_agents = [f'agent_{i}' for i in range(n_agents)]
    self.agents = []
    self._agent_players = None
    self._agent_last_health = None
    self._agent_unlocked = None
    self._agent_achievements = None

  @property
  def action_space(self):
    return env.DiscreteSpace(len(self._actions))

  @property
  def action_names(self):
    return self._actions

  @property
  def n_agents(self):
    return self._n_agents

  def player(self, agent):
    return self._agent_players[agent]

  def reset(self):
    self._episode += 1
    self._step = 0
    self._world.reset(seed=hash((self._seed, self._episode)) % (2 ** 31 - 1))
    self._update_time()
    self._agent_players = {}
    for index, (agent, pos) in enumerate(
        zip(self.possible_agents, self._spawn_points())):
      player = objects.Player(self._world, pos)
      if self._n_agents > 1:
        player.tint = TINTS[index % len(TINTS)]
      player.agent = agent
      player.friendly_fire = self._friendly_fire
      player.events = []
      self._world.add(player)
      self._agent_players[agent] = player
    self._players = list(self._agent_players.values())
    self._player = self._players[0]
    worldgen.generate_world(self._world, self._players)
    for player in self._players:
      # Starting areas are grass but large teams can extend past them.
      if self._world[player.pos][0] not in constants.walkable:
        self._world[player.pos] = 'grass'
    self.agents = list(self.possible_agents)
    self._agent_last_health = {
        agent: player.health for agent, player in self._agent_players.items()}
    self._agent_unlocked = {agent: set() for agent in self.possible_agents}
    self._agent_achievements = {
        agent: player.achievements.copy()
        for agent, player in self._agent_players.items()}
    return {agent: self._agent_obs(agent) for agent in self.agents}

  def step(self, actions):
    self._step += 1
    self._update_time()
    acting = list(self.agents)
    for agent in acting:
      action = actions.get(agent, 'noop')
      if not isinstance(action, str):
        action = self._actions[action]
      if action not in self._actions:
        raise ValueError(f'Unknown action {action} for {agent}.')
      self._agent_players[agent].action = action
      self._agent_players[agent].events = []
    for obj in self._update_order():
      if isinstance(obj, objects.Player) and obj.health <= 0:
        continue
      if self._near_player(obj, 2 * max(self._view)):
        obj.update()
    if self._step % 10 == 0:
      for chunk, objs in self._world.chunks.items():
        self._balance_chunk(chunk, objs)
    semantic = self._sem_view()
    over = bool(self._length and self._step >= self._length)
    obs, rewards, terminated, truncated, infos = {}, {}, {}, {}, {}
    for agent in acting:
      player = self._agent_players[agent]
      obs[agent] = self._agent_obs(agent)
      reward = (player.health - self._agent_last_health[agent]) / 10
      self._agent_last_health[agent] = player.health
      unlocked = {
          name for name, count in player.achievements.items()
          if count > 0 and name not in self._agent_unlocked[agent]}
      if unlocked:
        self._agent_unlocked[agent] |= unlocked
        reward += 1.0
      dead = player.health <= 0
      terminated[agent] = dead
      truncated[agent] = over and not dead
      infos[agent] = {
          'inventory': player.inventory.copy(),
          'achievements': player.achievements.copy(),
          'discount': 1 - float(dead),
          'semantic': semantic,
          'local_semantic': self._local_semantic(player, semantic),
          'nearby': self._nearby(player),
          'player_pos': player.pos,
          'facing': tuple(player.facing),
          'sleeping': player.sleeping,
          'daylight': float(self._world.daylight),
          'step': self._step,
          'reward': reward,
          'events': self._events(agent),
      }
      rewards[agent] = reward if self._reward else 0.0
    for agent in acting:
      if terminated[agent]:
        self._world.remove(self._agent_players[agent])
    self.agents = [
        agent for agent in acting
        if not terminated[agent] and not truncated[agent]]
    for info in infos.values():
      info['alive'] = len(self.agents)
    return obs, rewards, terminated, truncated, infos

  def render(self, size=None):
    """Render the whole world from above."""
    area = np.array(self._world.area)
    size = np.array(size if size is not None else 8 * area)
    unit = size // area
    canvas = np.zeros(tuple(size) + (3,), np.uint8)
    view = self._global_view(unit)
    border = (size - unit * area) // 2
    (x, y), (w, h) = border, view.shape[:2]
    canvas[x: x + w, y: y + h] = view
    return canvas.transpose((1, 0, 2))

  def render_agent(self, agent, size=None):
    """Render the local view of one agent, as given in its observation."""
    player = self._agent_players[agent]
    size = np.array(size if size is not None else self._size)
    unit = size // self._view
    canvas = np.zeros(tuple(size) + (3,), np.uint8)
    local_view = self._local_view(player, unit)
    item_view = self._item_view(player.inventory, unit)
    view = np.concatenate([local_view, item_view], 1)
    border = (size - (size // self._view) * self._view) // 2
    (x, y), (w, h) = border, view.shape[:2]
    canvas[x: x + w, y: y + h] = view
    return canvas.transpose((1, 0, 2))

  def _events(self, agent):
    player = self._agent_players[agent]
    events = list(player.events)
    previous = self._agent_achievements[agent]
    for name, count in player.achievements.items():
      if count > previous[name]:
        events.append({
            'type': 'achievement', 'name': name,
            'amount': count - previous[name]})
    self._agent_achievements[agent] = player.achievements.copy()
    return events

  def _agent_obs(self, agent):
    return self.render_agent(agent)

  def _update_order(self):
    objs = self._world.objects
    players = [obj for obj in objs if isinstance(obj, objects.Player)]
    others = [obj for obj in objs if not isinstance(obj, objects.Player)]
    if len(players) > 1:
      # Shuffle so that no agent always wins contested tiles and resources.
      players = [players[i] for i in self._world.random.permutation(
          len(players))]
    return players + others

  def _spawn_points(self):
    center = np.array(self._world.area) // 2
    if self._spawn == 'cluster':
      # Players stand one tile apart on a grid around the center.
      radius = int(np.ceil(np.sqrt(self._n_agents)))
      offsets = [
          (2 * dx, 2 * dy)
          for dx in range(-radius, radius + 1)
          for dy in range(-radius, radius + 1)]
      offsets = sorted(offsets, key=lambda o: (o[0] ** 2 + o[1] ** 2, o))
      points = [center + np.array(o) for o in offsets[:self._n_agents]]
    else:
      points = self._scattered_points()
    area = np.array(self._world.area)
    for point in points:
      assert (0 <= point).all() and (point < area).all(), point
    return [tuple(int(x) for x in point) for point in points]

  def _scattered_points(self):
    area = np.array(self._world.area)
    margin = np.minimum(max(self._view), area // 4)
    min_dist = max(area) / 2
    points = []
    while len(points) < self._n_agents:
      points = []
      for _ in range(1000):
        point = self._world.random.randint(margin, area - margin)
        dists = [np.abs(point - other).sum() for other in points]
        if all(dist >= max(min_dist, 1) for dist in dists):
          points.append(point)
          if len(points) == self._n_agents:
            break
      min_dist *= 0.8
    return points

  def _local_semantic(self, player, semantic):
    grid = self._local_view._grid
    offset = grid // 2
    area = np.array(self._world.area)
    crop = np.zeros(tuple(grid), semantic.dtype)
    lo = player.pos - offset
    src_lo = np.maximum(lo, 0)
    src_hi = np.minimum(lo + grid, area)
    dst_lo = src_lo - lo
    dst_hi = dst_lo + (src_hi - src_lo)
    crop[dst_lo[0]: dst_hi[0], dst_lo[1]: dst_hi[1]] = semantic[
        src_lo[0]: src_hi[0], src_lo[1]: src_hi[1]]
    return crop

  def _nearby(self, player):
    grid = self._local_view._grid
    offset = grid // 2
    nearby = []
    for obj in self._world.objects:
      if obj is player:
        continue
      rel = obj.pos - player.pos
      if not engine._inside((0, 0), rel + offset, grid):
        continue
      nearby.append({
          'type': type(obj).__name__.lower(),
          'offset': tuple(int(x) for x in rel),
          'health': obj.health,
          'agent': getattr(obj, 'agent', None),
      })
    return nearby
