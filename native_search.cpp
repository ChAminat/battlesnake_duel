// Original C++17 port of this project's Python Standard Duels fast engine.
// No fast-math: double ordering and terminal tie-breaks are retained.
#include "native_search.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
using U128=unsigned __int128;
using Clock=std::chrono::steady_clock;
static constexpr double WIN=100000.0, INF=std::numeric_limits<double>::infinity();
static constexpr int MAXBODY=272;
static thread_local std::string error_text;
struct Timeout {};
struct Body { int len=0,hp=0; std::array<int16_t,MAXBODY> cells{}; U128 mask=0; };
struct Position { Body a,b; U128 food=0; int turn=0; };
struct Geometry { int w,h,n,damage; U128 full,not_left,not_right,hazards; std::array<std::array<int,4>,121> neighbors{}; };
struct Option { Body body; U128 collision=0,eaten=0; };
static U128 pair128(uint64_t lo,uint64_t hi){return U128(lo)|(U128(hi)<<64);}
static U128 bit(int cell){return U128(1)<<cell;}
static int count(U128 x){return __builtin_popcountll(uint64_t(x))+__builtin_popcountll(uint64_t(x>>64));}
static double clamp(double value){return std::max(-WIN/2,std::min(WIN/2,value));}
static void validate(const BSInput& in){
 if(in.width<2||in.width>11||in.height<2||in.height>11)throw std::invalid_argument("unsupported board dimensions");
 int n=in.width*in.height;
 if(in.our_len<0||in.our_len>256||in.their_len<0||in.their_len>256)throw std::invalid_argument("body length outside0..256");
 if(in.turn<0||in.turn>1000000000||in.hazard_damage<0||in.hazard_damage>1000000)throw std::invalid_argument("invalid turn/hazard damage");
 if(in.our_health<-1000000||in.our_health>1000000||in.their_health<-1000000||in.their_health>1000000)throw std::invalid_argument("invalid health");
 for(int i=0;i<in.our_len;i++)if(in.ours[i]<0||in.ours[i]>=n)throw std::invalid_argument("our cell outside board");
 for(int i=0;i<in.their_len;i++)if(in.theirs[i]<0||in.theirs[i]>=n)throw std::invalid_argument("enemy cell outside board");
 U128 full=(bit(n)-1);
 if((pair128(in.food_lo,in.food_hi)|pair128(in.hazards_lo,in.hazards_hi))&~full)throw std::invalid_argument("food/hazard bits outside board");
}
static Geometry geometry(const BSInput& in){
 Geometry g{};g.w=in.width;g.h=in.height;g.n=g.w*g.h;g.damage=in.hazard_damage;g.full=bit(g.n)-1;g.hazards=pair128(in.hazards_lo,in.hazards_hi);
 U128 left=0,right=0;for(int y=0;y<g.h;y++){left|=bit(y*g.w);right|=bit(y*g.w+g.w-1);}g.not_left=g.full^left;g.not_right=g.full^right;
 for(int c=0;c<g.n;c++){int x=c%g.w,y=c/g.w;g.neighbors[c]={y+1<g.h?c+g.w:-1,x+1<g.w?c+1:-1,y?c-g.w:-1,x?c-1:-1};}return g;
}
static Position decode(const BSInput& in){
 Position p;p.a.len=in.our_len;p.b.len=in.their_len;p.a.hp=in.our_health;p.b.hp=in.their_health;p.food=pair128(in.food_lo,in.food_hi);p.turn=in.turn;
 for(int i=0;i<p.a.len;i++){p.a.cells[i]=in.ours[i];p.a.mask|=bit(in.ours[i]);}for(int i=0;i<p.b.len;i++){p.b.cells[i]=in.theirs[i];p.b.mask|=bit(in.theirs[i]);}return p;
}
static void encode(const Geometry& g,const Position&p,BSInput&out){
 if(p.a.len>256||p.b.len>256)throw std::invalid_argument("output body exceeds ABI256");
 out={};out.width=g.w;out.height=g.h;out.hazard_damage=g.damage;out.turn=p.turn;out.our_health=p.a.hp;out.their_health=p.b.hp;out.our_len=p.a.len;out.their_len=p.b.len;
 for(int i=0;i<p.a.len;i++)out.ours[i]=p.a.cells[i];
 for(int i=0;i<p.b.len;i++)out.theirs[i]=p.b.cells[i];
 out.food_lo=uint64_t(p.food);out.food_hi=uint64_t(p.food>>64);out.hazards_lo=uint64_t(g.hazards);out.hazards_hi=uint64_t(g.hazards>>64);
}
static U128 without_tail(const Body& b){
 U128 mask=b.mask;int tail=b.cells[b.len-1];for(int i=0;i<b.len-1;i++)if(b.cells[i]==tail)return mask;return mask&~bit(tail);
}
static std::array<Option,4> options(const Geometry&g,const Body&body,U128 food){
 std::array<Option,4> out{};if(!body.len)return out;U128 collision=without_tail(body);
 for(int a=0;a<4;a++){
  int head=g.neighbors[body.cells[0]][a];if(head<0)continue;auto &o=out[a];U128 hb=bit(head);o.eaten=hb&food;int hp=o.eaten?100:body.hp-1-((g.hazards&hb)?g.damage:0);if(hp<=0)continue;
  Body &b=o.body;b.len=body.len;b.hp=hp;b.cells[0]=head;for(int i=1;i<body.len;i++)b.cells[i]=body.cells[i-1];o.collision=collision;
  if(o.eaten){if(b.len>=MAXBODY)throw std::invalid_argument("internal body cap");b.cells[b.len]=b.cells[b.len-1];b.len++;o.collision|=bit(b.cells[b.len-1]);}
  b.mask=o.collision|hb;
 }return out;
}
static Position resolve(const Position&p,const Option&a,const Option&b){
 Position q;q.a=a.body;q.b=b.body;q.food=p.food&~(a.eaten|b.eaten);q.turn=p.turn+1;
 bool ad=q.a.len&&(bit(q.a.cells[0])&(a.collision|b.collision));bool bd=q.b.len&&(bit(q.b.cells[0])&(a.collision|b.collision));
 if(q.a.len&&q.b.len&&q.a.cells[0]==q.b.cells[0]){ad|=q.a.len<=q.b.len;bd|=q.b.len<=q.a.len;}
 if(ad)q.a=Body{};
 if(bd)q.b=Body{};
 return q;
}
static U128 expand(U128 m,const Geometry&g){return (((m&g.not_left)>>1)|((m&g.not_right)<<1)|(m<<g.w)|(m>>g.w))&g.full;}
static std::pair<U128,int> flood(U128 start,U128 blocked,const Geometry&g,U128 food){
 U128 seen=start,front=start,allowed=g.full&~blocked;int distance=0,meal=(start&food)?0:-1;
 while(front){front=expand(front,g)&allowed&~seen;distance++;if(meal<0&&(front&food))meal=distance;seen|=front;}return {seen,meal};
}
struct Region {U128 a,b;int am,bm;};
static Region regions(U128 a,U128 b,U128 blocked,int al,int bl,const Geometry&g,U128 food){
 Region r{a,b,(a&food)?0:-1,(b&food)?0:-1};U128 seen=a|b,allowed=g.full&~blocked;int distance=0;
 while(a||b){U128 na=expand(a,g)&allowed&~seen,nb=expand(b,g)&allowed&~seen,shared=na&nb;seen|=na|nb;if(al<=bl)na&=~shared;if(bl<=al)nb&=~shared;distance++;if(r.am<0&&(na&food))r.am=distance;if(r.bm<0&&(nb&food))r.bm=distance;r.a|=na;r.b|=nb;a=na;b=nb;}return r;
}
using Weights=std::array<double,12>;
static Weights weights(const double*p,uint32_t n){if(!p||n!=12)throw std::invalid_argument("expected12weights");Weights w;for(int i=0;i<12;i++){if(!std::isfinite(p[i]))throw std::invalid_argument("nonfinite weight");w[i]=p[i];}return w;}
// weights: space territory length food hunger health trap mobility center safe_space food_distance survival.
static double raw_score(const Geometry&g,const Position&p,const Weights&w){
 if(!p.a.len)return p.b.len?-WIN:0.;
 if(!p.b.len)return WIN;
 const Body&a=p.a,&b=p.b;int al=a.len,bl=b.len;U128 blocked=without_tail(a)|without_tail(b);
 auto ar=flood(bit(a.cells[0]),blocked,g,p.food),br=flood(bit(b.cells[0]),blocked,g,p.food);auto r=regions(bit(a.cells[0]),bit(b.cells[0]),blocked,al,bl,g,p.food);
 int aa=count(ar.first),ba=count(br.first),at=count(r.a),bt=count(r.b),lead=al-bl;bool a_tail=(ar.first&bit(a.cells[al-1]))&&a.cells[al-1]!=a.cells[0],b_tail=(br.first&bit(b.cells[bl-1]))&&b.cells[bl-1]!=b.cells[0];
 double advantage=std::min(lead,3)+.30*std::max(0,lead-3),score=w[2]*advantage;
 score+=w[0]*(aa-ba)/g.n;score+=1.8*w[1]*(at-bt)/g.n;score-=w[6]*std::max(0,al+2-aa)*(a_tail?.45:1.);
 double attack=(lead>0?1.:.25)*std::min(1.,double(at)/(al+4));score+=.50*attack*w[6]*std::max(0,bl+2-ba)*(b_tail?.45:1.);
 score-=w[9]*std::max(0,al+2-at);score+=.50*attack*w[9]*std::max(0,bl+2-bt)*(b_tail?.45:1.);
 score+=.45*w[9]*(double(std::min(at,al+12))/(al+12)-double(std::min(bt,bl+12))/(bl+12));
 int amob=0,bmob=0;for(int c:g.neighbors[a.cells[0]])amob+=c>=0&&!(blocked&bit(c));for(int c:g.neighbors[b.cells[0]])bmob+=c>=0&&!(blocked&bit(c));score+=w[7]*(amob-bmob);
 if(al>=8)score+=a_tail?5.:-3.;
 if(bl>=8)score-=b_tail?3.:-2.;
 score+=w[5]*(a.hp-b.hp);
 auto food_value=[&](int distance,int claimed,int hp,int length,int lead,int territory){if(distance<0)return -3.*std::max(0,30-hp);if(claimed>=0)distance=claimed;else distance+=4;double growth=lead<=0?1.:lead<=3?.7:.25,appetite=growth*std::min(1.,double(territory)/(length+3)),hunger=std::max(0.,45.-hp)/45.;double value=(w[3]*appetite+w[4]*hunger)/(distance+1);value-=w[10]*appetite*std::min(distance,6);value-=10.*std::max(0,distance+4-hp);return value;};
 score+=food_value(ar.second,r.am,a.hp,al,lead,at);score-=.65*food_value(br.second,r.bm,b.hp,bl,-lead,bt);
 double ac=std::abs(a.cells[0]%g.w-(g.w-1)/2.)+std::abs(a.cells[0]/g.w-(g.h-1)/2.),bc=std::abs(b.cells[0]%g.w-(g.w-1)/2.)+std::abs(b.cells[0]/g.w-(g.h-1)/2.);score-=w[8]*(ac-bc);return clamp(score);
}
static uint64_t mix64(uint64_t x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
struct Key {uint64_t a,b;};
static Key hash(const Position&p){
 Key k{0x243f6a8885a308d3ULL,0x13198a2e03707344ULL};auto add=[&](uint64_t v){k.a=mix64(k.a^(v+0x9e3779b97f4a7c15ULL));k.b=mix64(k.b+v+0xd1b54a32d192ed03ULL);};
 add(p.turn);add(uint32_t(p.a.hp));add(uint32_t(p.b.hp));add(p.a.len);for(int i=0;i<p.a.len;i++)add(uint16_t(p.a.cells[i]));add(0xffff);add(p.b.len);for(int i=0;i<p.b.len;i++)add(uint16_t(p.b.cells[i]));add(uint64_t(p.food));add(uint64_t(p.food>>64));return k;
}
static bool same(Key a,Key b){return a.a==b.a&&a.b==b.b;}
struct TTEntry {Key key{};double value=0;int16_t depth=-1;uint8_t kind=0;bool used=false;};
struct Hints {Key key{};std::array<double,4> values{{-2*WIN,-2*WIN,-2*WIN,-2*WIN}};std::array<int8_t,4> replies{{-1,-1,-1,-1}};int8_t preferred=-1;bool used=false;};
struct EvalEntry {Key key{};double value=0;bool used=false;};
struct Session {
 Geometry g;Position root;Weights w;double offset;Clock::time_point start,deadline,active_deadline;uint64_t nodes=0,node_limit=0,hits=0,entries=0;bool use_tt;
 std::vector<TTEntry> tt;std::vector<Hints> hints;std::vector<EvalEntry> evals;
 Session(const BSInput&i,const Weights&ww,double oo,double ms,uint64_t limit,bool use):g(geometry(i)),root(decode(i)),w(ww),offset(oo),start(Clock::now()),node_limit(limit),use_tt(use){
  deadline=ms<0?Clock::time_point::max():start+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double,std::milli>(ms));active_deadline=deadline;
  // ~18MB fixed tables per request; no process-global mutable search state.
  if(use_tt)tt.resize(1<<18);
  hints.resize(1<<16);evals.resize(1<<16);
 }
 void check(){if((node_limit&&nodes>=node_limit)||Clock::now()>=active_deadline)throw Timeout{};}
 bool terminal(const Position&p,double&v)const{int elapsed=p.turn-root.turn;if(!p.a.len){v=p.b.len?-WIN+elapsed:0.;return true;}if(!p.b.len){v=WIN-elapsed;return true;}return false;}
 double evaluation(const Position&p){double v;if(terminal(p,v))return v;Key k=hash(p);auto&e=evals[k.a&(evals.size()-1)];if(e.used&&same(e.key,k))return e.value;v=clamp(raw_score(g,p,w)+offset);e={k,v,true};return v;}
 double cached_eval(const Position&p){double v;if(terminal(p,v))return v;Key k=hash(p);auto&e=evals[k.a&(evals.size()-1)];return e.used&&same(e.key,k)?e.value:0.;}
 Hints& hint(Key k){auto&h=hints[k.a&(hints.size()-1)];if(!h.used||!same(h.key,k)){h=Hints{};h.key=k;h.used=true;}return h;}
 double search(const Position&p,int depth,double alpha,double beta){
  check();nodes++;double value;if(terminal(p,value))return value;if(depth==0)return evaluation(p);
  Key k=hash(p);size_t slot=(k.a^mix64(uint64_t(depth)))&((1<<18)-1);double original_alpha=alpha,original_beta=beta;
  if(use_tt){auto&e=tt[slot];if(e.used&&e.depth==depth&&same(e.key,k)){hits++;if(e.kind==0)return e.value;if(e.kind==2)alpha=std::max(alpha,e.value);else beta=std::min(beta,e.value);if(alpha>=beta)return e.value;}}
  original_alpha=alpha;original_beta=beta;auto aa=options(g,p.a,p.food),bb=options(g,p.b,p.food);Hints previous=hint(k);std::array<int,4> order{{0,1,2,3}};U128 blockers=bb[0].body.len?bb[0].collision:0;
  auto safe=[&](int a){return aa[a].body.len&&!(bit(aa[a].body.cells[0])&(aa[a].collision|blockers));};
  std::stable_sort(order.begin(),order.end(),[&](int a,int b){if((a==previous.preferred)!=(b==previous.preferred))return a==previous.preferred;if(safe(a)!=safe(b))return safe(a)>safe(b);return bool(aa[a].eaten)>bool(aa[b].eaten);});
  std::stable_sort(order.begin(),order.end(),[&](int a,int b){if((a==previous.preferred)!=(b==previous.preferred))return a==previous.preferred;return previous.values[a]>previous.values[b];});
  double best=-INF;int selected=-1;for(int a:order){double worst=INF;int reply=-1;std::array<Position,4> child;std::array<double,4> child_hint;std::array<int,4> ro{{0,1,2,3}};for(int b=0;b<4;b++){child[b]=resolve(p,aa[a],bb[b]);child_hint[b]=cached_eval(child[b]);}
   std::stable_sort(ro.begin(),ro.end(),[&](int b,int c){if((b==previous.replies[a])!=(c==previous.replies[a]))return b==previous.replies[a];return child_hint[b]<child_hint[c];});
   for(int b:ro){double v=search(child[b],depth-1,std::max(alpha,best),std::min(beta,worst));if(v<worst){worst=v;reply=b;}if(worst<=std::max(alpha,best))break;}
   previous.replies[a]=reply;previous.values[a]=worst;if(worst>best){best=worst;selected=a;}if(best>=beta)break;
  }
  previous.preferred=selected;hint(k)=previous;uint8_t kind=best<=original_alpha?1:best>=original_beta?2:0;
  if(use_tt){auto&e=tt[slot];if(!e.used)entries++;e={k,best,int16_t(depth),kind,true};}return best;
 }
 void stats(BSResult&out){out.nodes=nodes;out.tt_hits=hits;out.tt_entries=entries;}
 BSResult run(int maxdepth,double main_ms,int fixed){
  if(maxdepth<1||maxdepth>16)throw std::invalid_argument("depth outside1..16");
  if(root.a.len+maxdepth>MAXBODY||root.b.len+maxdepth>MAXBODY)throw std::invalid_argument("body plus depth exceeds internal cap");
  double terminal_value;
  if(terminal(root,terminal_value)){
   BSResult out{};out.depth=fixed?maxdepth:1;out.score=terminal_value;
   for(int a=0;a<4;a++)out.root_values[a]=terminal_value;
   stats(out);return out;
  }
  auto old_deadline=active_deadline;active_deadline=main_ms<0?deadline:std::min(deadline,start+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double,std::milli>(main_ms)));
  BSResult out{};auto aa=options(g,root.a,root.food),bb=options(g,root.b,root.food);std::array<std::array<Position,4>,4> children;std::array<std::array<double,4>,4> immediate;
  for(int a=0;a<4;a++){out.root_values[a]=INF;for(int b=0;b<4;b++){children[a][b]=resolve(root,aa[a],bb[b]);double v=immediate[a][b]=evaluation(children[a][b]);if(v<out.root_values[a]){out.root_values[a]=v;out.replies[a]=b;}}}
  out.move_index=0;for(int a=1;a<4;a++)if(out.root_values[a]>out.root_values[out.move_index])out.move_index=a;out.depth=1;out.score=out.root_values[out.move_index];
  int first=fixed?maxdepth:2;for(int depth=first;depth<=maxdepth;depth++){
   if(depth==1)break;
   BSResult next=out;std::array<int,4> order{{0,1,2,3}};
   std::stable_sort(order.begin(),order.end(),[&](int a,int b){if((a==out.move_index)!=(b==out.move_index))return a==out.move_index;return out.root_values[a]>out.root_values[b];});
   try{double best=-INF;int selected=out.move_index;for(int a:order){double worst=INF;int reply=out.replies[a];bool pruned=false;std::array<int,4> ro{{0,1,2,3}};
     std::stable_sort(ro.begin(),ro.end(),[&](int b,int c){if((b==out.replies[a])!=(c==out.replies[a]))return b==out.replies[a];return immediate[a][b]<immediate[a][c];});
     for(int b:ro){double v=search(children[a][b],depth-1,best,worst);if(v<worst){worst=v;reply=b;}if(worst<=best){pruned=true;break;}}
     next.root_values[a]=worst;next.root_bounds[a]=pruned?1:0;next.replies[a]=reply;if(worst>best){best=worst;selected=a;}
    }check();next.move_index=selected;next.depth=depth;next.score=best;out=next;if(!fixed&&(best<-WIN/2||best>WIN/2))break;
   }catch(const Timeout&){out.interrupted=1;out.status=1;break;}
  }stats(out);active_deadline=old_deadline;return out;
 }
};
static void compatible(const Session&s,const BSInput&i){validate(i);if(i.width!=s.g.w||i.height!=s.g.h||i.hazard_damage!=s.g.damage||pair128(i.hazards_lo,i.hazards_hi)!=s.g.hazards)throw std::invalid_argument("session context mismatch");}
extern "C" {
uint32_t bs_abi_version(){return 1;}
const char*bs_error(){return error_text.c_str();}
const char*bs_source_sha256(){return SNAKE_SOURCE_SHA256;}
const char*bs_header_sha256(){return SNAKE_HEADER_SHA256;}
const char*bs_compiler(){return __VERSION__;}
int bs_transition(const BSInput*i,int a,int b,BSInput*out){try{if(!i||!out||a<0||a>3||b<0||b>3)throw std::invalid_argument("invalid transition argument");validate(*i);auto g=geometry(*i);auto p=decode(*i);auto aa=options(g,p.a,p.food),bb=options(g,p.b,p.food);encode(g,resolve(p,aa[a],bb[b]),*out);return 0;}catch(const std::exception&e){error_text=e.what();return -1;}}
int bs_evaluate(const BSInput*i,const double*w,uint32_t n,double offset,double*out){try{if(!i||!out||!std::isfinite(offset))throw std::invalid_argument("invalid evaluate argument");validate(*i);auto p=decode(*i);double v=raw_score(geometry(*i),p,weights(w,n));*out=p.a.len&&p.b.len?clamp(v+offset):v;return 0;}catch(const std::exception&e){error_text=e.what();return -1;}}
void*bs_create(const BSInput*i,const double*w,uint32_t n,double offset,double ms,uint64_t limit,int use){try{if(!i||!std::isfinite(offset)||!std::isfinite(ms)||ms< -1)throw std::invalid_argument("invalid session arguments");validate(*i);return new Session(*i,weights(w,n),offset,ms,limit,use!=0);}catch(const std::exception&e){error_text=e.what();return nullptr;}}
void bs_destroy(void*p){delete static_cast<Session*>(p);}
int bs_search(void*p,const BSInput*i,int depth,double alpha,double beta,double*out){try{if(!p||!i||!out||depth<0||depth>16||std::isnan(alpha)||std::isnan(beta)||alpha>=beta)throw std::invalid_argument("invalid search argument");auto&s=*static_cast<Session*>(p);compatible(s,*i);*out=s.search(decode(*i),depth,alpha,beta);return 0;}catch(const Timeout&){return 1;}catch(const std::exception&e){error_text=e.what();return -1;}}
int bs_iterative(void*p,int depth,double main_ms,int fixed,BSResult*out){try{if(!p||!out||!std::isfinite(main_ms)||main_ms< -1)throw std::invalid_argument("invalid iteration argument");*out=static_cast<Session*>(p)->run(depth,main_ms,fixed);return 0;}catch(const Timeout&){return 1;}catch(const std::exception&e){error_text=e.what();return -1;}}
int bs_matrix(void*p,int depth,double*out){try{if(!p||!out||depth<1||depth>16)throw std::invalid_argument("invalid matrix argument");auto&s=*static_cast<Session*>(p);double terminal_value;if(s.terminal(s.root,terminal_value)){s.check();std::fill(out,out+16,terminal_value);return 0;}auto aa=options(s.g,s.root.a,s.root.food),bb=options(s.g,s.root.b,s.root.food);double temporary[16];for(int a=0;a<4;a++)for(int b=0;b<4;b++)temporary[a*4+b]=s.search(resolve(s.root,aa[a],bb[b]),depth-1,-2*WIN,2*WIN);s.check();std::copy(temporary,temporary+16,out);return 0;}catch(const Timeout&){return 1;}catch(const std::exception&e){error_text=e.what();return -1;}}
int bs_stats(void*p,BSResult*out){if(!p||!out)return -1;static_cast<Session*>(p)->stats(*out);return 0;}
}
