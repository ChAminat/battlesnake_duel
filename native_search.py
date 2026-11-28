"""Optional original C++17 search, explicit fallback, ABI1 and bounded requests.

The C++ session is private to one request and ctypes CDLL releases the GIL.
No decision treats an incomplete root matrix as exact. Python remains the
portable fallback; its equal wall-time strength is not assumed to match C++.
"""
from contextlib import AbstractContextManager
import ctypes as C
import hashlib
import json
from math import isfinite
from pathlib import Path
from threading import Lock
from time import perf_counter

ROOT = Path(__file__).resolve().parent
BINARY = ROOT / '_native_search.so'
WEIGHT_NAMES = ('space','territory','length','food','hunger','health','trap',
                'mobility','center','safe_space','food_distance','survival')
BOUND_NAMES = ('exact','upper','lower')

class NativeTimeout(TimeoutError):
    pass

class UnsupportedNative(ValueError):
    pass

class _Input(C.Structure):
    _fields_ = [(x,C.c_int32) for x in ('width','height','hazard_damage','turn',
                'our_health','their_health','our_len','their_len')] + [
                ('ours',C.c_int16*256),('theirs',C.c_int16*256),
                ('food_lo',C.c_uint64),('food_hi',C.c_uint64),
                ('hazards_lo',C.c_uint64),('hazards_hi',C.c_uint64)]

class _Result(C.Structure):
    _fields_ = [(x,C.c_int32) for x in ('move_index','depth','interrupted','status')] + [
        ('nodes',C.c_uint64),('score',C.c_double),('root_values',C.c_double*4),
        ('root_bounds',C.c_int32*4),('replies',C.c_int32*4),
        ('tt_hits',C.c_uint64),('tt_entries',C.c_uint64)]

_LIB = None
_LIB_SIGNATURE = None
_LOAD_ERROR = None
_LOCK = Lock()

def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def _signature():
    return tuple((p.stat().st_mtime_ns,p.stat().st_size) for p in
                 (ROOT/'native_search.cpp',ROOT/'native_search.h',BINARY))

def _load():
    global _LIB, _LIB_SIGNATURE, _LOAD_ERROR
    try:
        sig = _signature()
    except OSError as exc:
        _LOAD_ERROR = str(exc)
        return None
    with _LOCK:
        if _LIB is not None and sig == _LIB_SIGNATURE:
            return _LIB
        if _LIB is not None:
            _LOAD_ERROR = 'Native sources/binary changed after process loaded them; restart required'
            return None
        try:
            lib = C.CDLL(str(BINARY))
            lib.bs_abi_version.argtypes=[];lib.bs_abi_version.restype=C.c_uint32
            for name in ('bs_error','bs_source_sha256','bs_header_sha256','bs_compiler'):
                getattr(lib,name).argtypes=[];getattr(lib,name).restype=C.c_char_p
            if lib.bs_abi_version()!=1:
                raise ValueError('Unsupported native ABI')
            if lib.bs_source_sha256().decode()!=_sha(ROOT/'native_search.cpp'):
                raise ValueError('Stale native binary: C++ source hash mismatch')
            if lib.bs_header_sha256().decode()!=_sha(ROOT/'native_search.h'):
                raise ValueError('Stale native binary: header hash mismatch')
            lib.bs_transition.argtypes=[C.POINTER(_Input),C.c_int,C.c_int,C.POINTER(_Input)];lib.bs_transition.restype=C.c_int
            lib.bs_evaluate.argtypes=[C.POINTER(_Input),C.POINTER(C.c_double),C.c_uint32,C.c_double,C.POINTER(C.c_double)];lib.bs_evaluate.restype=C.c_int
            lib.bs_create.argtypes=[C.POINTER(_Input),C.POINTER(C.c_double),C.c_uint32,C.c_double,C.c_double,C.c_uint64,C.c_int];lib.bs_create.restype=C.c_void_p
            lib.bs_destroy.argtypes=[C.c_void_p];lib.bs_destroy.restype=None
            lib.bs_search.argtypes=[C.c_void_p,C.POINTER(_Input),C.c_int,C.c_double,C.c_double,C.POINTER(C.c_double)];lib.bs_search.restype=C.c_int
            lib.bs_iterative.argtypes=[C.c_void_p,C.c_int,C.c_double,C.c_int,C.POINTER(_Result)];lib.bs_iterative.restype=C.c_int
            lib.bs_matrix.argtypes=[C.c_void_p,C.c_int,C.POINTER(C.c_double)];lib.bs_matrix.restype=C.c_int
            lib.bs_stats.argtypes=[C.c_void_p,C.POINTER(_Result)];lib.bs_stats.restype=C.c_int
            _LIB=lib;_LIB_SIGNATURE=sig;_LOAD_ERROR=None
            return lib
        except (OSError,ValueError,AttributeError) as exc:
            _LOAD_ERROR=str(exc)
            return None

def available():
    return _load() is not None

def backend_info():
    lib=_load()
    def optional_sha(path):
        try:
            return _sha(path)
        except OSError:
            return None
    info={'available':lib is not None,'active':lib is not None,
          'backend':'native_cpp' if lib is not None else 'python_fallback',
          'abi_version':1,'abi':1,'reason':_LOAD_ERROR,
          'source_sha256':optional_sha(ROOT/'native_search.cpp'),
          'header_sha256':optional_sha(ROOT/'native_search.h'),
          'binary_sha256':optional_sha(BINARY),
          'compiler':lib.bs_compiler().decode() if lib is not None else None,
          'embedded_source_sha256':lib.bs_source_sha256().decode() if lib is not None else None,
          'embedded_header_sha256':lib.bs_header_sha256().decode() if lib is not None else None,
          'flags':['-O3','-std=c++17','-shared','-fPIC','-fno-fast-math','-Wall','-Wextra'],
          'supported_board_max':[11,11],'body_input_cap':256,
          'memory_scope':'bounded local tables per request, less than64MiB',
          'physics_scope':'standard duels, current food only'}
    return info

native_info=backend_info

def _check(code,lib):
    if code==1:
        raise NativeTimeout('Native shared deadline or node limit reached')
    if code:
        raise ValueError(lib.bs_error().decode())

def _encode(context,position):
    width,height=int(context.width),int(context.height)
    if not (2<=width<=11 and 2<=height<=11):
        raise UnsupportedNative('Native backend supports boards2..11 in each dimension')
    ours,theirs=tuple(position.ours),tuple(position.theirs)
    if len(ours)>256 or len(theirs)>256:
        raise UnsupportedNative('Native input body cap is256 cells')
    n=width*height
    if any(type(cell) is not int or not 0<=cell<n for cell in ours+theirs):
        raise ValueError('Native body cell must be an on-board integer')
    food,hazards=int(position.food),int(context.hazards)
    if food<0 or hazards<0 or (food|hazards)>>n:
        raise ValueError('Native food/hazard mask contains off-board cells')
    values=(int(context.hazard_damage),int(position.turn),int(position.our_health),int(position.their_health))
    if not (0<=values[0]<=1000000 and 0<=values[1]<=1000000000 and
            -1000000<=values[2]<=1000000 and -1000000<=values[3]<=1000000):
        raise ValueError('Native health/turn/hazard value outside supported integer range')
    result=_Input(width,height,*values,len(ours),len(theirs))
    for i,cell in enumerate(ours):result.ours[i]=cell
    for i,cell in enumerate(theirs):result.theirs[i]=cell
    mask=(1<<64)-1
    result.food_lo=food&mask;result.food_hi=food>>64
    result.hazards_lo=hazards&mask;result.hazards_hi=hazards>>64
    return result

def _weights(weights):
    values=[float(weights[name]) for name in WEIGHT_NAMES]
    if not all(map(isfinite,values)):
        raise ValueError('Nonfinite native weight')
    return (C.c_double*12)(*values)

def _lib_required():
    lib=_load()
    if lib is None:raise UnsupportedNative(_LOAD_ERROR or 'Native library unavailable')
    return lib

def _action(a):
    if isinstance(a,str):
        try:return ('up','right','down','left').index(a)
        except ValueError:raise ValueError('Unknown direction') from None
    if type(a) is not int or not 0<=a<4:raise ValueError('Action must be0..3')
    return a

def transition(context,position,our_action,enemy_action):
    lib=_lib_required();encoded=_encode(context,position);out=_Input()
    _check(lib.bs_transition(C.byref(encoded),_action(our_action),_action(enemy_action),C.byref(out)),lib)
    ours=tuple(out.ours[:out.our_len]);theirs=tuple(out.theirs[:out.their_len])
    mask=lambda body:sum(1<<cell for cell in set(body))
    return type(position)(ours,theirs,out.our_health,out.their_health,
                          int(out.food_lo)|(int(out.food_hi)<<64),mask(ours),mask(theirs),out.turn)

def fast_score(context,position,weights,live_offset=0.0):
    lib=_lib_required();encoded=_encode(context,position);w=_weights(weights);value=C.c_double()
    if not isfinite(float(live_offset)):raise ValueError('Nonfinite live offset')
    _check(lib.bs_evaluate(C.byref(encoded),w,12,float(live_offset),C.byref(value)),lib)
    return value.value

def _result(result):
    return {'move_index':result.move_index,'move':('up','right','down','left')[result.move_index],
            'depth':result.depth,'score':result.score,'nodes':result.nodes,
            'root_values':list(result.root_values),'root_bounds':[BOUND_NAMES[i] for i in result.root_bounds],
            'replies':list(result.replies),'interrupted':bool(result.interrupted),
            'tt_hits':result.tt_hits,'tt_entries':result.tt_entries}

class NativeSession(AbstractContextManager):
    def __init__(self,context,root,weights,*,budget_ms=80.0,live_offset=100.0,node_limit=0,use_tt=True):
        self.lib=_lib_required();self.context=context;self.root=root
        self._encoded=_encode(context,root);self._weights=_weights(weights)
        ms=-1.0 if budget_ms is None else float(budget_ms)
        if not isfinite(ms) or (budget_ms is not None and ms<0):raise ValueError('Invalid budget')
        if type(node_limit) is not int or node_limit<0 or node_limit>2**63-1:raise ValueError('Invalid node limit')
        self.pointer=self.lib.bs_create(C.byref(self._encoded),self._weights,12,float(live_offset),ms,node_limit,int(bool(use_tt)))
        if not self.pointer:raise ValueError(self.lib.bs_error().decode())
    def __enter__(self):return self
    def close(self):
        if getattr(self,'pointer',None):self.lib.bs_destroy(self.pointer);self.pointer=None
    def __exit__(self,*args):self.close()
    def __del__(self):self.close()
    def _open(self):
        if not self.pointer:raise ValueError('Native session is closed')
    def search(self,position,depth,alpha=-200000.0,beta=200000.0):
        self._open();encoded=_encode(self.context,position);out=C.c_double()
        _check(self.lib.bs_search(self.pointer,C.byref(encoded),int(depth),float(alpha),float(beta),C.byref(out)),self.lib)
        return out.value
    def iterative(self,max_depth=8,main_budget_ms=None):
        self._open();out=_Result();ms=-1.0 if main_budget_ms is None else float(main_budget_ms)
        _check(self.lib.bs_iterative(self.pointer,int(max_depth),ms,0,C.byref(out)),self.lib)
        return _result(out)
    def fixed_depth(self,depth):
        self._open();out=_Result();_check(self.lib.bs_iterative(self.pointer,int(depth),-1.0,1,C.byref(out)),self.lib)
        result=_result(out)
        if result['depth']!=depth or result['interrupted']:raise NativeTimeout('Fixed depth did not complete')
        return result
    def complete_matrix(self,depth):
        self._open();out=(C.c_double*16)();_check(self.lib.bs_matrix(self.pointer,int(depth),out),self.lib)
        return [list(out[a*4:a*4+4]) for a in range(4)]
    def stats(self):
        self._open();out=_Result();_check(self.lib.bs_stats(self.pointer,C.byref(out)),self.lib)
        return {'nodes':out.nodes,'tt_hits':out.tt_hits,'tt_entries':out.tt_entries}

def choose_move_with_info(payload,*,engine,budget_ms=30.0,max_depth=6,weights=None,
                          _live_offset=100.0,_depth_cap=12,_root_hook=None,_reserve_ms=15.0,
                          _absolute_deadline=None):
    """Drop-in main-search hook for duel.py; preserves its existing root policy."""
    E=engine;clock=E.perf_counter;started=clock()
    def fallback(reason):
        remaining_budget=max(0.0,float(budget_ms)-(clock()-started)*1000)
        if _absolute_deadline is not None:
            remaining_budget=min(remaining_budget,max(0.0,(_absolute_deadline-clock())*1000))
        move,info=E._v5_choose_move_with_info(payload,budget_ms=remaining_budget,max_depth=max_depth,
            weights=weights,_live_offset=_live_offset,_depth_cap=_depth_cap,
            _root_hook=_root_hook,_reserve_ms=_reserve_ms)
        info.update(backend='python_fallback',native_backend_active=False,native_fallback_reason=reason)
        return move,info
    if not available():return fallback(_LOAD_ERROR or 'Native binary missing')
    state=E.parse_state(payload);you_id=str(payload['you']['id']);game=payload.get('game',{})
    standard=(game.get('ruleset',{}).get('name')=='standard' and game.get('map','standard')=='standard')
    if len(state.snakes)!=2 or not standard:return fallback('Only Standard Duels use native search')
    try:
        context,root=E._fast_encode_state(state,you_id);_encode(context,root)
    except (UnsupportedNative,ValueError):return fallback('Unsupported board/body input')
    w=E._weights(weights);budget_ms=min(max(0.,float(budget_ms)),350.,max(0.,float(game.get('timeout',500))-100.))
    max_depth=max(1,min(int(max_depth),_depth_cap,12));final_deadline=started+budget_ms/1000
    if _absolute_deadline is not None:
        if not isfinite(float(_absolute_deadline)):raise ValueError('Invalid outer deadline')
        final_deadline=min(final_deadline,float(_absolute_deadline))
    reserve_ms=max(0.,min(float(_reserve_ms),budget_ms));main_deadline=final_deadline-reserve_ms/1000
    directions=tuple(E.DIRECTIONS)
    aa=E._fast_options(context,root.ours,root.our_health,root.our_mask,root.food)
    bb=E._fast_options(context,root.theirs,root.their_health,root.their_mask,root.food)
    children={(a,b):E._fast_resolve(root,aa[a],bb[b]) for a in range(4) for b in range(4)}
    remaining=max(0.,(final_deadline-clock())*1000)
    with NativeSession(context,root,w,budget_ms=remaining,live_offset=_live_offset) as session:
        # C++ creation/TT allocation also consumes this request's original deadline.
        main_remaining=max(0.,remaining-reserve_ms)
        result=session.iterative(max_depth,main_budget_ms=main_remaining)
        fast_chosen=chosen=result['move_index'];fast_score_value=result['score'];values=dict(enumerate(result['root_values']))
        replies=dict(enumerate(result['replies']));losing_tiebreak={}
        if fast_score_value<-E.WIN/2 and clock()<main_deadline:
            remaining_ms=max(0.,(main_deadline-clock())*1000)
            if remaining_ms>=2.:
                proposal,legacy_info=E._legacy_choose_move_with_info(payload,budget_ms=remaining_ms*.90,
                    max_depth=2,weights=weights,_skip_robust=True)
                alternative=directions.index(proposal)
                immediate_safe={a for a in range(4) if all(children[a,b].ours or not children[a,b].theirs for b in range(4))}
                complete=(legacy_info.get('depth',0)>=2 and not legacy_info.get('survival',{}).get('incomplete',False)
                          and clock()<main_deadline)
                eligible=not immediate_safe or alternative in immediate_safe
                losing_tiebreak={'proposed_move':proposal,'used':False,'complete':complete,
                    'immediate_safe_filter_passed':eligible,'scope':'forecast_only_after_all_pure_actions_lose',
                    'forecast':legacy_info.get('survival',{})}
                if complete and eligible:chosen=alternative;losing_tiebreak['used']=chosen!=fast_chosen
        def search(position,depth,alpha,beta,recurse=None):
            if clock()>=final_deadline:raise E._SearchTimeout
            try:return session.search(position,depth,alpha,beta)
            except NativeTimeout:raise E._SearchTimeout from None
        def evaluate(position):
            elapsed=position.turn-root.turn
            if not position.ours:return -E.WIN+elapsed if position.theirs else 0.
            if not position.theirs:return E.WIN-elapsed
            return fast_score(context,position,w,_live_offset)
        hook={}
        if _root_hook is not None:
            try:
                chosen,hook=_root_hook(context=context,root=root,children=children,ours=aa,theirs=bb,
                    chosen=chosen,minimax_chosen=fast_chosen,minimax_score=fast_score_value,
                    completed_values=values,replies=replies,depth=result['depth'],deadline=final_deadline,
                    search=search,evaluate=evaluate,table={})
            except E._SearchTimeout:hook={'refinement_interrupted':True}
        stats=session.stats()
    return directions[chosen],{'backend':'native_cpp','native_backend_active':True,'native_abi_version':1,
        'native_fallback_reason':None,'strategy_version':'6.2.0-native-prototype1',
        'losing_tiebreak':losing_tiebreak,'depth':result['depth'],'depth_cap':max_depth,
        'nodes':stats['nodes'],'score':round(values[chosen],3),'minimax_move':directions[fast_chosen],
        'minimax_score':fast_score_value,'root_values':{directions[a]:round(v,3) for a,v in values.items()},
        'root_bounds':{directions[a]:kind for a,kind in enumerate(result['root_bounds'])},
        'incomplete_iteration':result['interrupted'],'root_values_are_bounds_for_pruned_alternatives':True,
        'transposition_entries':stats['tt_entries'],'native_tt_hits':stats['tt_hits'],
        'evaluated_positions':None,'survival':{},'robust_safety':{},
        'elapsed_ms':(clock()-started)*1000,'model_scope':'simultaneous_maximin_current_food_no_future_spawns',**hook}
