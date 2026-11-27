"""按场次连号的封账超差累计与顺序停机判定。

场次号从 1 起连号。封账记录可能乱序到达，只有从 1 起连续到场的前缀
会按号累计；缺号之后的场次单独保留，不能跨过缺号累计。

统计使用只向基准上方下注的混合似然比 e 过程：

* 每个场次在基准超差率 ``p0`` 下，观测到 ``outside`` 条超差的条件概率由
  ``Binomial(n, p0)`` 给出；对任一备择率 ``q > p0`` 的逐场似然比是
  ``(q/p0)^o * ((1-q)/(1-p0))^(n-o)``。
* 对 ``q`` 取一组合格备择做混合，权重只依赖此前场次，因此每个场次的乘子
  在 ``H0: p_k <= p0`` 下条件期望不超过 1，累计财富 ``E_k`` 是非负上鞅。
* 由 Ville 不等式，``P(任一场次后 E_k >= 1/alpha) <= alpha``。这样整轮
  查看次数无须预先固定，误报停机概率仍被约定值 ``alpha`` 限制。
* 备择只取严格高于基准的率，即“预计的本场超差比例始终不高于基准”时
  不会向下下注，也就不会因为数据偏好而误停。

暂扣规则独立于 e 过程：缺号存在、且任一已到场次超差严格过半时先暂扣；
补齐且未越线后，状态由纯函数重新计算而自动解除。正式停机依据取按号
首次越线的场次；同一场次重复或并发补报只确认一次。
"""

import math
from dataclasses import dataclass

DEFAULT_ALPHA = 0.05
DEFAULT_PRIOR_STRENGTH = 8.0
ALTERNATIVE_COUNT = 16
MAJORITY = 0.5
RATE_FLOOR = 1e-6
RATE_CEILING = 1 - 1e-6


@dataclass(frozen=True)
class SealedSession:
    """一个封账场次的抽检结果。"""

    session_no: int
    n: int
    outside: int

    @property
    def outside_rate(self):
        return self.outside / self.n

    @property
    def over_majority(self):
        return self.outside > MAJORITY * self.n


@dataclass(frozen=True)
class SessionEvidence:
    session_no: int
    n: int
    outside: int
    outside_rate: float
    over_majority: bool
    included: bool
    cumulative_n: int | None
    cumulative_outside: int | None
    cumulative_rate: float | None
    predicted_rate: float
    log_e: float | None
    crossed: bool

    def as_row(self):
        return {
            'session_no': self.session_no,
            'n': self.n,
            'outside': self.outside,
            'outside_pct': 100 * self.outside_rate,
            'over_majority': self.over_majority,
            'included': self.included,
            'cumulative_n': self.cumulative_n,
            'cumulative_outside': self.cumulative_outside,
            'cumulative_pct': None if self.cumulative_rate is None else 100 * self.cumulative_rate,
            'predicted_pct': 100 * self.predicted_rate,
            'log_e': self.log_e,
            'crossed': self.crossed,
        }


@dataclass(frozen=True)
class MonitoringState:
    baseline_rate: float
    alpha: float
    prior_strength: float
    status: str
    contiguous_end: int
    missing: list
    held_sessions: list
    first_crossing: int | None
    cumulative_n: int
    cumulative_outside: int
    cumulative_rate: float
    log_e: float
    sessions: list

    @property
    def crossing_e(self):
        return 1 / self.alpha

    @property
    def current_e(self):
        return math.exp(min(self.log_e, 700.0))

    @property
    def released(self):
        return self.status == 'monitoring' and bool(self.sessions)

    @property
    def handover(self):
        def _numbers(values):
            return '、'.join(str(value) for value in values)

        if not self.sessions:
            message = '尚无封账记录。'
        elif self.status == 'stopped':
            message = (
                f'按号第 {self.first_crossing} 场首次越线，累计超差 {100 * self.cumulative_rate:.2f}%，'
                '作为正式停机依据。'
            )
        elif self.status == 'held':
            message = f'缺号 {_numbers(self.missing)}，且场次 {_numbers(self.held_sessions)} 超差过半，先暂扣待补齐。'
        elif self.status == 'waiting':
            message = f'缺号 {_numbers(self.missing)}，未见超差过半，继续等待补齐。'
        else:
            message = '按号连号且未越线，解除暂扣并正常放行。'
        return {
            'status': self.status,
            'formal_stop_session': self.first_crossing,
            'held_sessions': list(self.held_sessions),
            'missing': list(self.missing),
            'released': self.released,
            'message': message,
        }

    def as_dict(self):
        return {
            'baseline_pct': 100 * self.baseline_rate,
            'alpha': self.alpha,
            'prior_strength': self.prior_strength,
            'status': self.status,
            'contiguous_end': self.contiguous_end,
            'missing': list(self.missing),
            'held_sessions': list(self.held_sessions),
            'first_crossing': self.first_crossing,
            'cumulative_n': self.cumulative_n,
            'cumulative_outside': self.cumulative_outside,
            'cumulative_pct': 100 * self.cumulative_rate,
            'log_e': self.log_e,
            'e_value': self.current_e,
            'crossing_e': self.crossing_e,
            'released': self.released,
            'handover': self.handover,
            'sessions': [item.as_row() for item in self.sessions],
        }


def sealed_from_diameters(session_no, diameters, lower, upper):
    """按已签公差把一批实测口径折算成封账结果，等于边界按公差内计。"""
    values = list(diameters)
    if not values:
        raise ValueError(f'场次 {session_no} 没有实测口径')
    return SealedSession(session_no, len(values), counts_outside(values, lower, upper))


def counts_outside(diameters, lower, upper):
    """统计严格落在公差区间之外的测件数；恰在边界上算公差内。"""
    return sum(1 for value in diameters if value < lower or value > upper)


def _validated(sessions):
    ordered = sorted(sessions, key=lambda item: item.session_no)
    seen = set()
    for session in ordered:
        if not isinstance(session, SealedSession):
            raise ValueError('封账记录须为 SealedSession')
        if type(session.session_no) is not int or session.session_no < 1:
            raise ValueError('封账场次号须为从 1 起的正整数')
        if type(session.n) is not int or session.n < 1:
            raise ValueError(f'场次 {session.session_no} 的封账测件数须为正整数')
        if type(session.outside) is not int or not 0 <= session.outside <= session.n:
            raise ValueError(f'场次 {session.session_no} 的超差数须为 0 至封账测件数之间的整数')
        if session.session_no in seen:
            raise ValueError('封账场次号重复，同一场次只能确认一次')
        seen.add(session.session_no)
    return ordered


def _checked_rate(value, label):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f'{label}须为有限数值')
    return float(value)


def _logsumexp(values):
    largest = max(values)
    if largest == -math.inf:
        return -math.inf
    return largest + math.log(sum(math.exp(value - largest) for value in values))


def _rate_grid(baseline):
    span = 1 - baseline
    return [baseline + span * index / (ALTERNATIVE_COUNT + 1) for index in range(1, ALTERNATIVE_COUNT + 1)]


def _log_bernoulli_ratio(n, outside, candidate, baseline):
    ratio = outside * math.log(candidate / baseline)
    if n > outside:
        ratio += (n - outside) * math.log((1 - candidate) / (1 - baseline))
    return ratio


def _log_mixture_factor(n, outside, baseline, predicted):
    """单场混合似然比，权重只依赖此前场次给出的预测率，故可预测。"""
    grid = _rate_grid(baseline)
    span = 1 - baseline
    centre = min(max(predicted, baseline), grid[-1])
    sigma = max(span / 6, 0.02)
    log_kernel = [-0.5 * ((candidate - centre) / sigma) ** 2 for candidate in grid]
    normalizer = _logsumexp(log_kernel)
    terms = []
    for candidate, kernel in zip(grid, log_kernel):
        weight = 0.5 / len(grid) + 0.5 * math.exp(kernel - normalizer)
        terms.append(math.log(weight) + _log_bernoulli_ratio(n, outside, candidate, baseline))
    return _logsumexp(terms)


def evaluate(sessions, baseline_rate, alpha=DEFAULT_ALPHA, prior_strength=DEFAULT_PRIOR_STRENGTH):
    """汇总乱序到达的封账记录，返回累计证据、暂扣与正式停机判定。"""
    baseline = min(max(_checked_rate(baseline_rate, '基准超差率'), RATE_FLOOR), RATE_CEILING)
    alpha = _checked_rate(alpha, '整轮误报停机概率')
    if not 0 < alpha < 1:
        raise ValueError('整轮误报停机概率须在 0 与 1 之间')
    prior_strength = _checked_rate(prior_strength, '预计超差率的先验强度')
    if prior_strength <= 0:
        raise ValueError('预计超差率的先验强度须为正数')

    ordered = _validated(sessions)
    present = {session.session_no: session for session in ordered}
    highest = max(present, default=0)
    missing = [number for number in range(1, highest + 1) if number not in present]
    contiguous_end = 0
    while contiguous_end + 1 in present:
        contiguous_end += 1

    prior_a = baseline * prior_strength
    prior_b = (1 - baseline) * prior_strength
    log_threshold = -math.log(alpha)
    cumulative_n = 0
    cumulative_outside = 0
    log_e = 0.0
    first_crossing = None
    evidence = {}

    for number in range(1, contiguous_end + 1):
        session = present[number]
        predicted = (prior_a + cumulative_outside) / (prior_a + prior_b + cumulative_n)
        log_e += _log_mixture_factor(session.n, session.outside, baseline, predicted)
        cumulative_n += session.n
        cumulative_outside += session.outside
        crossed = log_e >= log_threshold
        if crossed and first_crossing is None:
            first_crossing = number
        evidence[number] = SessionEvidence(
            session_no=number, n=session.n, outside=session.outside, outside_rate=session.outside_rate,
            over_majority=session.over_majority, included=True,
            cumulative_n=cumulative_n, cumulative_outside=cumulative_outside,
            cumulative_rate=cumulative_outside / cumulative_n, predicted_rate=predicted,
            log_e=log_e, crossed=crossed,
        )

    trailing_predicted = (prior_a + cumulative_outside) / (prior_a + prior_b + cumulative_n)
    for number in sorted(present):
        if number in evidence:
            continue
        session = present[number]
        evidence[number] = SessionEvidence(
            session_no=number, n=session.n, outside=session.outside, outside_rate=session.outside_rate,
            over_majority=session.over_majority, included=False,
            cumulative_n=None, cumulative_outside=None, cumulative_rate=None,
            predicted_rate=trailing_predicted, log_e=None, crossed=False,
        )

    held_sessions = [session.session_no for session in ordered if session.over_majority]
    if first_crossing is not None:
        status = 'stopped'
    elif missing and held_sessions:
        status = 'held'
    elif missing:
        status = 'waiting'
    else:
        status = 'monitoring'

    return MonitoringState(
        baseline_rate=baseline, alpha=alpha, prior_strength=prior_strength, status=status,
        contiguous_end=contiguous_end, missing=missing, held_sessions=held_sessions,
        first_crossing=first_crossing, cumulative_n=cumulative_n, cumulative_outside=cumulative_outside,
        cumulative_rate=(cumulative_outside / cumulative_n) if cumulative_n else 0.0,
        log_e=log_e, sessions=[evidence[number] for number in sorted(evidence)],
    )
