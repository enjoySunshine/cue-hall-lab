import { describe, expect, it } from 'vitest';
import createGraph from 'ngraph.graph';
import { aGreedy, aStar, nba } from '../index.js';

// 六个站位。data.x 是横坐标，data.y 是高坐标。
const STATIONS = {
  门: { x: 0, y: 0 },
  廊: { x: 4, y: 0 },
  梯: { x: 4, y: 3 },
  台: { x: 9, y: 3 },
  侧: { x: 9, y: 0 },
  场: { x: 13, y: 0 },
};

// 七条边只从先写的站通向后写的站。
const LINKS = [
  { from: '门', to: '廊', weight: 2 },
  { from: '廊', to: '梯', weight: 2 },
  { from: '梯', to: '台', weight: 2 },
  { from: '台', to: '场', weight: 2 },
  { from: '廊', to: '侧', weight: 9 },
  { from: '侧', to: '场', weight: 2 },
  { from: '台', to: '侧', weight: 1 },
];

const TARGET = '场';
const WEIGHT_BY_EDGE = new Map(LINKS.map((link) => [`${link.from}->${link.to}`, link.weight]));

function buildCueHallGraph({ blockPlatformToHall = false } = {}) {
  const graph = createGraph();

  for (const [id, position] of Object.entries(STATIONS)) {
    graph.addNode(id, { ...position });
  }

  for (const link of LINKS) {
    const blocked = blockPlatformToHall && link.from === '台' && link.to === '场';
    graph.addLink(link.from, link.to, { weight: link.weight, blocked });
  }

  return graph;
}

function ids(path) {
  return path.map((node) => node.id);
}

// ngraph.path 的单向 A* / NBA* 按重建顺序返回：目标在前、起点在后。
// 因此把返回数组反转，才是人物从门走向场的实际经过顺序。
function walkingOrder(returnedPath) {
  const returnedIds = returnedPath.map((nodeOrId) => (typeof nodeOrId === 'string' ? nodeOrId : nodeOrId.id));
  return [...returnedIds].reverse();
}

function edgeWeightsInWalkingOrder(returnedPath) {
  const walk = walkingOrder(returnedPath);
  return weightsForDirectedWalk(walk);
}

// 故事按接口返回顺序念边权：例如六站返回 [场,侧,台,...]，
// 对应的有向边依次是 侧->场、台->侧、梯->台、廊->梯、门->廊。
function edgeWeightsInReturnedOrder(returnedPath) {
  const returned = returnedPath.map((nodeOrId) => (typeof nodeOrId === 'string' ? nodeOrId : nodeOrId.id));
  return weightsForDirectedWalk([...returned].reverse()).reverse();
}

function weightsForDirectedWalk(walk) {
  return walk.slice(0, -1).map((from, index) => {
    const to = walk[index + 1];
    const weight = WEIGHT_BY_EDGE.get(`${from}->${to}`);
    if (weight === undefined) throw new Error(`Story graph has no directed edge ${from}->${to}`);
    return weight;
  });
}

function routeWeight(returnedPath) {
  return edgeWeightsInWalkingOrder(returnedPath).reduce((sum, weight) => sum + weight, 0);
}

const weightDistance = (_fromNode, _toNode, link) => link.data.weight;
const manhattanHeuristic = (fromNode, toNode) => aStar.l1(fromNode.data, toNode.data);
const euclideanHeuristic = (fromNode, toNode) => aStar.l2(fromNode.data, toNode.data);

// 只在当前站的出边中，选择估计到目标更近的下一站；不回溯、不累计边权。
function walkTowardCloserEstimate(distanceToTarget) {
  const graph = buildCueHallGraph();
  const route = ['门'];
  const visited = new Set(route);
  let current = '门';

  while (current !== TARGET) {
    const candidates = [];
    graph.forEachLinkedNode(
      current,
      (neighbor, link) => {
        if (link.fromId === current && !visited.has(neighbor.id)) candidates.push(neighbor);
      },
      true,
    );

    expect(candidates.length).toBeGreaterThan(0);
    candidates.sort((a, b) => distanceToTarget(a.data, STATIONS[TARGET]) - distanceToTarget(b.data, STATIONS[TARGET]));

    current = candidates[0].id;
    route.push(current);
    visited.add(current);
  }

  return route;
}

// 独立按七条有向边枚举，避免只复述某个 pathfinder 的返回值。
function enumerateDoorToHallRoutes({ blockPlatformToHall = false } = {}) {
  const routes = [];

  function visit(current, route, cost) {
    if (current === TARGET) {
      routes.push({ route: [...route], cost });
      return;
    }

    for (const link of LINKS) {
      if (link.from !== current) continue;
      if (blockPlatformToHall && link.to === TARGET && current === '台') continue;
      if (route.includes(link.to)) continue;
      visit(link.to, [...route, link.to], cost + link.weight);
    }
  }

  visit('门', ['门'], 0);
  return routes.sort((a, b) => a.cost - b.cost || a.route.join('>').localeCompare(b.route.join('>')));
}

describe('cue-hall backstage walk', () => {
  it('locks the six coordinates and seven one-way weighted edges', () => {
    const graph = buildCueHallGraph();

    expect(Object.keys(STATIONS)).toHaveLength(6);
    for (const [id, position] of Object.entries(STATIONS)) {
      expect(graph.getNode(id).data).toEqual(position);
    }

    expect(LINKS).toHaveLength(7);
    for (const link of LINKS) {
      const storedLink = graph.getLink(link.from, link.to);
      expect(storedLink).toBeTruthy();
      expect(storedLink.data.weight).toBe(link.weight);
      // 边保持单向：反向查询不应得到同一条边。
      expect(graph.getLink(link.to, link.from)).toBeUndefined();
    }
  });

  it('enumerates the three possible door-to-hall walks before a closure', () => {
    expect(enumerateDoorToHallRoutes()).toEqual([
      { route: ['门', '廊', '梯', '台', '场'], cost: 8 },
      { route: ['门', '廊', '梯', '台', '侧', '场'], cost: 9 },
      { route: ['门', '廊', '侧', '场'], cost: 13 },
    ]);

    expect(enumerateDoorToHallRoutes({ blockPlatformToHall: true })).toEqual([
      { route: ['门', '廊', '梯', '台', '侧', '场'], cost: 9 },
      { route: ['门', '廊', '侧', '场'], cost: 13 },
    ]);
  });

  it('walks by step count and returns the four-station side corridor', () => {
    const graph = buildCueHallGraph();
    const path = aStar(graph, { oriented: true }).find('门', TARGET);

    expect(ids(path)).toEqual(['场', '侧', '廊', '门']);
    expect(path).toHaveLength(4);
    expect(walkingOrder(path)).toEqual(['门', '廊', '侧', '场']);
    expect(edgeWeightsInWalkingOrder(path)).toEqual([2, 9, 2]);
    expect(edgeWeightsInReturnedOrder(path)).toEqual([2, 9, 2]);
    expect(routeWeight(path)).toBe(13);
  });

  it('walks by edge weight and stops on the five-station total of 8', () => {
    const graph = buildCueHallGraph();
    const path = aStar(graph, { oriented: true, distance: weightDistance }).find('门', TARGET);

    expect(ids(path)).toEqual(['场', '台', '梯', '廊', '门']);
    expect(path).toHaveLength(5);
    expect(walkingOrder(path)).toEqual(['门', '廊', '梯', '台', '场']);
    expect(edgeWeightsInWalkingOrder(path)).toEqual([2, 2, 2, 2]);
    expect(edgeWeightsInReturnedOrder(path)).toEqual([2, 2, 2, 2]);

    const total = routeWeight(path);
    expect(total).toBe(8);
    // 这一趟收边权时必须停在 8，不能把四站侧廊的 13 当成结果。
    expect(total).not.toBe(13);
    expect(13 - total).toBe(5);
  });

  it('locks every quoted coordinate estimate to the hall', () => {
    const expectedManhattan = { 门: 13, 廊: 9, 梯: 12, 台: 7, 侧: 4, 场: 0 };
    const expectedEuclidean = {
      门: 13,
      廊: 9,
      梯: 9.486832980505138,
      台: 5,
      侧: 4,
      场: 0,
    };

    for (const [id, expected] of Object.entries(expectedManhattan)) {
      expect(aStar.l1(STATIONS[id], STATIONS[TARGET])).toBe(expected);
    }

    for (const [id, expected] of Object.entries(expectedEuclidean)) {
      expect(aStar.l2(STATIONS[id], STATIONS[TARGET])).toBe(expected);
    }

    // 梯到场：横差 9、高差 3，9² + 3² = 90。
    expect(9 * 9 + 3 * 3).toBe(90);
    expect(aStar.l2(STATIONS.梯, STATIONS[TARGET])).toBe(Math.sqrt(90));

    // 台到场：横差 4、高差 3，4² + 3² = 25，直线距离正好 5。
    expect(4 * 4 + 3 * 3).toBe(25);
    expect(aStar.l2(STATIONS.台, STATIONS[TARGET])).toBe(5);

    // 门、廊、侧三点在同一水平线上，两种估计相同。
    for (const id of ['门', '廊', '侧']) {
      expect(aStar.l1(STATIONS[id], STATIONS[TARGET])).toBe(aStar.l2(STATIONS[id], STATIONS[TARGET]));
    }

    // 台的横竖估计比直线估计多 2；梯的横竖估计也明显多出一截。
    expect(aStar.l1(STATIONS.台, STATIONS[TARGET]) - aStar.l2(STATIONS.台, STATIONS[TARGET])).toBe(2);
    expect(
      aStar.l1(STATIONS.梯, STATIONS[TARGET]) - aStar.l2(STATIONS.梯, STATIONS[TARGET]),
    ).toBeCloseTo(12 - Math.sqrt(90), 14);
  });

  it('uses Manhattan estimates with edge weights and returns the four-station route', () => {
    const graph = buildCueHallGraph();
    const path = aStar(graph, {
      oriented: true,
      distance: weightDistance,
      heuristic: manhattanHeuristic,
    }).find('门', TARGET);

    expect(ids(path)).toEqual(['场', '侧', '廊', '门']);
    expect(path).toHaveLength(4);
    expect(routeWeight(path)).toBe(13);
  });

  it('uses Euclidean estimates with edge weights and returns the five-station route', () => {
    const graph = buildCueHallGraph();
    const path = aStar(graph, {
      oriented: true,
      distance: weightDistance,
      heuristic: euclideanHeuristic,
    }).find('门', TARGET);

    expect(ids(path)).toEqual(['场', '台', '梯', '廊', '门']);
    expect(path).toHaveLength(5);
    expect(routeWeight(path)).toBe(8);
  });

  it('only moves to the closer next station when starting at Door under either estimate', () => {
    expect(walkTowardCloserEstimate(aStar.l1)).toEqual(['门', '廊', '侧', '场']);
    expect(walkTowardCloserEstimate(aStar.l2)).toEqual(['门', '廊', '侧', '场']);

    const graph = buildCueHallGraph();
    for (const heuristic of [manhattanHeuristic, euclideanHeuristic]) {
      const path = aGreedy(graph, {
        oriented: true,
        distance: weightDistance,
        heuristic,
      }).find('门', TARGET);

      // aGreedy 的这条故事路径按从门到场的方向返回。
      expect(ids(path)).toEqual(['门', '廊', '侧', '场']);
    }
  });

  it('finds both ends together with NBA* under blind, Manhattan, and Euclidean estimates', () => {
    const cases = [
      {
        name: 'Euclidean',
        heuristic: euclideanHeuristic,
        expected: ['场', '台', '梯', '廊', '门'],
        cost: 8,
      },
      {
        name: 'Manhattan',
        heuristic: manhattanHeuristic,
        expected: ['场', '侧', '廊', '门'],
        cost: 13,
      },
      {
        name: 'blind edge-weight accumulation',
        heuristic: undefined,
        expected: ['场', '台', '梯', '廊', '门'],
        cost: 8,
      },
    ];

    for (const testCase of cases) {
      const graph = buildCueHallGraph();
      const options = { oriented: true, distance: weightDistance };
      if (testCase.heuristic) options.heuristic = testCase.heuristic;

      const path = nba(graph, options).find('门', TARGET);
      expect(ids(path), testCase.name).toEqual(testCase.expected);
      expect(routeWeight(path), testCase.name).toBe(testCase.cost);
    }
  });

  it('seals Platform->Hall and reroutes to the six-station cost-9 walk', () => {
    const graph = buildCueHallGraph({ blockPlatformToHall: true });
    const path = aStar(graph, {
      oriented: true,
      distance: weightDistance,
      blocked: (_fromNode, _toNode, link) => link.data.blocked,
    }).find('门', TARGET);

    expect(ids(path)).toEqual(['场', '侧', '台', '梯', '廊', '门']);
    expect(path).toHaveLength(6);
    expect(walkingOrder(path)).toEqual(['门', '廊', '梯', '台', '侧', '场']);
    expect(edgeWeightsInWalkingOrder(path)).toEqual([2, 2, 2, 1, 2]);
    expect(edgeWeightsInReturnedOrder(path)).toEqual([2, 1, 2, 2, 2]);

    const total = routeWeight(path);
    expect(total).toBe(9);
    expect(total - 8).toBe(1);
    expect(13 - total).toBe(4);
  });

  it('keeps every edge one-way: Hall cannot return to Door', () => {
    const graph = buildCueHallGraph();
    const reversePath = aStar(graph, { oriented: true, distance: weightDistance }).find(TARGET, '门');

    expect(reversePath).toEqual([]);
    expect(reversePath).toHaveLength(0);

    const forwardPath = aStar(graph, { oriented: true, distance: weightDistance }).find('门', TARGET);
    expect(ids(forwardPath)).toEqual(['场', '台', '梯', '廊', '门']);
  });
});
