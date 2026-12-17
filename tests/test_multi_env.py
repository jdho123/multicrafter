import json

import numpy as np
import pytest

import crafter
from crafter import objects


def _check_world(world):
  objs = world.objects
  positions = [tuple(obj.pos) for obj in objs]
  assert len(positions) == len(set(positions))
  for obj in objs:
    assert world[obj.pos][1] is obj
  assert (world._obj_map > 0).sum() == len(objs)


def test_single_agent_matches_env():
  for seed in range(3):
    single = crafter.Env(seed=seed, length=300)
    multi = crafter.MultiEnv(n_agents=1, seed=seed, length=300)
    random = np.random.RandomState(seed)
    assert (single.reset() == multi.reset()['agent_0']).all()
    done = False
    while not done:
      action = random.randint(0, single.action_space.n)
      obs, reward, done, info = single.step(action)
      mobs, mrew, mterm, mtrunc, minfo = multi.step({'agent_0': action})
      assert (obs == mobs['agent_0']).all()
      assert reward == mrew['agent_0']
      assert done == (mterm['agent_0'] or mtrunc['agent_0'])
      assert info['inventory'] == minfo['agent_0']['inventory']
      assert (info['semantic'] == minfo['agent_0']['semantic']).all()
    assert multi.agents == []


@pytest.mark.parametrize('spawn', ['cluster', 'scattered'])
def test_random_agents_keep_world_consistent(spawn):
  env = crafter.MultiEnv(n_agents=4, seed=0, length=500, spawn=spawn)
  random = np.random.RandomState(0)
  obs = env.reset()
  assert sorted(obs) == env.possible_agents
  starts = [env.player(agent).pos for agent in env.agents]
  assert len({tuple(pos) for pos in starts}) == 4
  for pos in starts:
    assert env._world[pos][0] in crafter.constants.walkable
  while env.agents:
    before = list(env.agents)
    actions = {
        agent: random.randint(0, env.action_space.n) for agent in env.agents}
    obs, rewards, terminated, truncated, infos = env.step(actions)
    assert sorted(obs) == sorted(before)
    assert obs[before[0]].shape == (64, 64, 3)
    for agent in before:
      player = env.player(agent)
      if terminated[agent]:
        assert player.removed and agent not in env.agents
      else:
        assert not player.removed
    _check_world(env._world)
  assert env._step <= 500


def test_episode_ends_when_last_agent_dies():
  env = crafter.MultiEnv(n_agents=3, seed=0)
  env.reset()
  env.player('agent_0').health = 0
  _, _, terminated, truncated, infos = env.step({})
  assert terminated == {'agent_0': True, 'agent_1': False, 'agent_2': False}
  assert not any(truncated.values())
  assert env.agents == ['agent_1', 'agent_2']
  assert infos['agent_1']['alive'] == 2
  for agent in env.agents:
    env.player(agent).health = 0
  _, _, terminated, _, _ = env.step({})
  assert terminated == {'agent_1': True, 'agent_2': True}
  assert env.agents == []


def test_dead_agents_do_not_act():
  env = crafter.MultiEnv(n_agents=2, seed=0)
  env.reset()
  player = env.player('agent_0')
  player.health = 0
  pos = player.pos.copy()
  env.step({'agent_0': 'move_left'})
  assert (player.pos == pos).all()
  assert player.removed
  _, rewards, _, _, _ = env.step({'agent_0': 'move_left', 'agent_1': 'noop'})
  assert list(rewards) == ['agent_1']


def test_truncation_at_length():
  env = crafter.MultiEnv(n_agents=2, seed=0, length=5)
  env.reset()
  for _ in range(4):
    _, _, _, truncated, _ = env.step({})
    assert not any(truncated.values())
  _, _, terminated, truncated, _ = env.step({})
  assert all(truncated.values()) and not any(terminated.values())
  assert env.agents == []


def test_zombie_attacks_nearest_player():
  env = crafter.MultiEnv(n_agents=2, seed=0)
  env.reset()
  world = env._world
  for obj in world.objects:
    if not isinstance(obj, objects.Player):
      world.remove(obj)
  near, far = env.player('agent_0'), env.player('agent_1')
  world.move(near, (20, 20))
  world.move(far, (20, 26))
  for x in range(18, 23):
    for y in range(18, 29):
      world[x, y] = 'grass'
  zombie = objects.Zombie(world, (20, 22), env._players)
  world.add(zombie)
  assert zombie.nearest_player(env._players) == (near, 2)
  for _ in range(20):
    zombie.update()
  assert near.health < 9 and far.health == 9


def test_skeleton_ignores_removed_players():
  env = crafter.MultiEnv(n_agents=2, seed=0)
  env.reset()
  skeleton = objects.Skeleton(env._world, (0, 0), env._players)
  env._world.remove(env.player('agent_0'))
  assert skeleton.nearest_player(env._players)[0] is env.player('agent_1')
  env._world.remove(env.player('agent_1'))
  assert skeleton.nearest_player(env._players) == (None, np.inf)
  skeleton.update()  # Wanders without a target.


def test_contested_tile_has_one_winner():
  env = crafter.MultiEnv(n_agents=2, seed=0)
  env.reset()
  world = env._world
  a, b = env.player('agent_0'), env.player('agent_1')
  for pos in [(40, 40), (40, 41), (40, 42)]:
    world[pos] = 'grass'
    if world[pos][1]:
      world.remove(world[pos][1])
  world.move(a, (40, 40))
  world.move(b, (40, 42))
  env.step({'agent_0': 'move_down', 'agent_1': 'move_up'})
  assert tuple(a.pos) == (40, 41) or tuple(b.pos) == (40, 41)
  assert tuple(a.pos) != tuple(b.pos)
  _check_world(world)


def test_update_order_is_shuffled_and_seeded():
  def winners(seed):
    env = crafter.MultiEnv(n_agents=2, seed=seed)
    env.reset()
    return [tuple(env._update_order()[0].pos) for _ in range(20)]
  assert winners(0) == winners(0)
  assert len(set(winners(0))) == 2


def test_runs_are_reproducible():
  def run(seed):
    env = crafter.MultiEnv(n_agents=3, seed=seed, length=200)
    random = np.random.RandomState(seed)
    env.reset()
    trace = []
    while env.agents:
      actions = {a: random.randint(0, 17) for a in env.agents}
      obs, rewards, _, _, _ = env.step(actions)
      trace.append([(a, obs[a].sum(), rewards[a]) for a in sorted(obs)])
    return trace
  assert run(1) == run(1)


def test_observations():
  env = crafter.MultiEnv(n_agents=2, seed=0)
  env.reset()
  _, _, _, _, infos = env.step({})
  info = infos['agent_0']
  assert info['local_semantic'].shape == (9, 7)
  assert info['facing'] == (0, 1)
  others = [x for x in info['nearby'] if x['agent'] == 'agent_1']
  other = env.player('agent_1').pos - env.player('agent_0').pos
  assert others == [{
      'type': 'player', 'offset': tuple(other), 'health': 9,
      'agent': 'agent_1'}]
  center = info['local_semantic'][4, 3]
  assert center == env._sem_view._obj_ids[objects.Player]
  image = env.render()
  assert image.shape == (512, 512, 3) and image.dtype == np.uint8
  assert env.render((300, 300)).shape == (300, 300, 3)


def test_actions_by_name_index_and_default():
  env = crafter.MultiEnv(n_agents=2, seed=0)
  env.reset()
  env.step({'agent_0': 'move_left', 'agent_1': 2})
  assert env.player('agent_0').facing == (-1, 0)
  assert env.player('agent_1').facing == (1, 0)
  env.step({})
  assert env.player('agent_0').action == 'noop'
  with pytest.raises(ValueError):
    env.step({'agent_0': 'fly'})


def _face_each_other(env):
  world = env._world
  a, b = env.player('agent_0'), env.player('agent_1')
  for pos in [(40, 40), (40, 41)]:
    world[pos] = 'grass'
    if world[pos][1]:
      world.remove(world[pos][1])
  world.move(a, (40, 40))
  world.move(b, (40, 41))
  a.facing = (0, 1)
  b.facing = (0, -1)
  return a, b


def test_give_actions():
  env = crafter.MultiEnv(n_agents=2, seed=0, give=True)
  assert env.action_space.n == len(env.action_names) == 17 + 14
  assert 'give_food' in env.action_names
  assert 'give_health' not in env.action_names
  env.reset()
  a, b = _face_each_other(env)
  a.inventory['wood'] = 3
  env.step({'agent_0': 'give_wood'})
  assert a.inventory['wood'] == 2 and b.inventory['wood'] == 1
  env.step({'agent_0': env.action_names.index('give_wood')})
  assert a.inventory['wood'] == 1 and b.inventory['wood'] == 2
  b.inventory['stone'] = 9
  a.inventory['stone'] = 1
  env.step({'agent_0': 'give_stone'})
  assert a.inventory['stone'] == 1 and b.inventory['stone'] == 9
  a.facing = (1, 0)
  env.step({'agent_0': 'give_wood'})
  assert a.inventory['wood'] == 1


def test_give_is_disabled_by_default():
  env = crafter.MultiEnv(n_agents=2, seed=0)
  assert env.action_space.n == 17
  env.reset()
  with pytest.raises(ValueError):
    env.step({'agent_0': 'give_wood'})


@pytest.mark.parametrize('friendly_fire', [False, True])
def test_friendly_fire(friendly_fire):
  env = crafter.MultiEnv(n_agents=2, seed=0, friendly_fire=friendly_fire)
  env.reset()
  a, b = _face_each_other(env)
  a.inventory['stone_sword'] = 1
  b._recover = 0
  env.step({'agent_0': 'do'})
  assert b.health == (6 if friendly_fire else 9)


def test_recorder(tmp_path):
  env = crafter.MultiEnv(n_agents=2, seed=0, length=20)
  env = crafter.MultiRecorder(env, tmp_path, agent_videos=True)
  env.reset()
  env.player('agent_0').health = 0
  while env.agents:
    env.step({agent: 'noop' for agent in env.agents})
  lines = (tmp_path / 'stats.jsonl').read_text().splitlines()
  stats = {x['agent']: x for x in map(json.loads, lines)}
  assert stats['agent_0']['length'] == 1
  assert stats['agent_1']['length'] == 20
  assert 'achievement_collect_wood' in stats['agent_1']
  videos = sorted(path.name for path in tmp_path.glob('*.mp4'))
  assert len(videos) == 3
  assert any(name.endswith('-agent_1.mp4') for name in videos)


def test_semantic_names():
  env = crafter.MultiEnv(n_agents=2, seed=0)
  env.reset()
  names = env.semantic_names
  assert names[0] is None
  assert set(crafter.constants.materials) <= set(names.values())
  assert {'player', 'zombie', 'cow', 'arrow'} <= set(names.values())
  _, _, _, _, infos = env.step({})
  info = infos['agent_0']
  assert names[info['local_semantic'][4, 3]] == 'player'
  pos = env.player('agent_0').pos
  assert names[info['semantic'][tuple(pos)]] == 'player'
  material = env._world[pos + (1, 0)][0]
  if env._world[pos + (1, 0)][1] is None:
    assert names[info['local_semantic'][5, 3]] == material


def test_daylight_and_step():
  env = crafter.MultiEnv(n_agents=2, seed=0)
  env.reset()
  daylight = []
  for step in range(1, 301):
    for agent in env.agents:
      env.player(agent).health = 9  # Survive the night.
    _, _, _, _, infos = env.step({})
    assert infos['agent_0']['step'] == step
    assert infos['agent_0']['daylight'] == infos['agent_1']['daylight']
    daylight.append(infos['agent_0']['daylight'])
  assert all(0 <= x <= 1 for x in daylight)
  assert min(daylight) < 0.1 and max(daylight) > 0.9


def _events(infos, agent, kind):
  return [x for x in infos[agent]['events'] if x['type'] == kind]


def test_events_explain_health_loss():
  env = crafter.MultiEnv(n_agents=4, seed=0, length=1000)
  random = np.random.RandomState(0)
  env.reset()
  health = {agent: 9 for agent in env.agents}
  sources = set()
  while env.agents:
    actions = {a: random.randint(0, 17) for a in env.agents}
    _, _, _, _, infos = env.step(actions)
    for agent, info in infos.items():
      after = info['inventory']['health']
      damage = sum(x['amount'] for x in _events(infos, agent, 'damage'))
      sources |= {x['source'] for x in _events(infos, agent, 'damage')}
      # Health can regenerate by at most one point in the same step.
      assert health[agent] - after in (damage, damage - 1)
      health[agent] = after
  assert sources and sources <= {
      'zombie', 'arrow', 'lava', 'hunger', 'thirst', 'fatigue'}


def test_damage_event_sources():
  env = crafter.MultiEnv(n_agents=2, seed=0, friendly_fire=True)
  env.reset()
  a, b = _face_each_other(env)
  a.inventory['wood_sword'] = 1
  _, _, _, _, infos = env.step({'agent_0': 'do'})
  assert _events(infos, 'agent_1', 'damage') == [
      {'type': 'damage', 'amount': 2, 'source': 'agent_0'}]
  assert infos['agent_0']['events'] == []
  b.damage(3, 'zombie')
  b.inventory['food'] = 0
  b._recover = -15
  _, _, _, _, infos = env.step({})
  assert _events(infos, 'agent_1', 'damage') == [
      {'type': 'damage', 'amount': 1, 'source': 'hunger'}]
  b.damage(9, 'arrow')  # Damage is capped by the remaining health.
  assert b.events[-1] == {'type': 'damage', 'amount': 3, 'source': 'arrow'}


def test_lava_event():
  env = crafter.MultiEnv(n_agents=2, seed=0)
  env.reset()
  a, _ = _face_each_other(env)
  env._world[40, 39] = 'lava'
  _, _, terminated, _, infos = env.step({'agent_0': 'move_up'})
  assert terminated['agent_0']
  assert _events(infos, 'agent_0', 'damage') == [
      {'type': 'damage', 'amount': 9, 'source': 'lava'}]


def test_received_and_achievement_events():
  env = crafter.MultiEnv(n_agents=2, seed=0, give=True)
  env.reset()
  a, b = _face_each_other(env)
  a.inventory['wood'] = 1
  _, _, _, _, infos = env.step({'agent_0': 'give_wood'})
  assert _events(infos, 'agent_1', 'received') == [
      {'type': 'received', 'item': 'wood', 'amount': 1, 'source': 'agent_0'}]
  env._world[40, 39] = 'tree'
  a.facing = (0, -1)
  _, _, _, _, infos = env.step({'agent_0': 'do'})
  assert _events(infos, 'agent_0', 'achievement') == [
      {'type': 'achievement', 'name': 'collect_wood', 'amount': 1}]
  env._world[40, 39] = 'tree'  # Collecting turns the tree into grass.
  _, _, _, _, infos = env.step({'agent_0': 'do'})
  assert _events(infos, 'agent_0', 'achievement') == [
      {'type': 'achievement', 'name': 'collect_wood', 'amount': 1}]
  _, _, _, _, infos = env.step({})
  assert infos['agent_0']['events'] == []


def test_single_agent_env_records_no_events():
  env = crafter.Env(seed=0)
  env.reset()
  env._player.damage(1, 'zombie')
  assert env._player.events is None and env._player.health == 8
