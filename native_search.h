#ifndef BATTLESNAKE_NATIVE_SEARCH_H
#define BATTLESNAKE_NATIVE_SEARCH_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* ABI1: index=y*width+x, actions up/right/down/left=0/1/2/3.
   2<=width,height<=11, bodies<=256, all cells on-board. */
typedef struct {
 int32_t width,height,hazard_damage,turn,our_health,their_health,our_len,their_len;
 int16_t ours[256],theirs[256];
 uint64_t food_lo,food_hi,hazards_lo,hazards_hi;
} BSInput;
typedef struct {
 int32_t move_index,depth,interrupted,status;
 uint64_t nodes;
 double score,root_values[4];
 int32_t root_bounds[4],replies[4]; /* exact=0, upper=1, lower=2 */
 uint64_t tt_hits,tt_entries;
} BSResult;
uint32_t bs_abi_version(void);
const char* bs_error(void);
const char* bs_source_sha256(void);
const char* bs_header_sha256(void);
const char* bs_compiler(void);
int bs_transition(const BSInput*,int,int,BSInput*);
int bs_evaluate(const BSInput*,const double*,uint32_t,double,double*);
void* bs_create(const BSInput*,const double*,uint32_t,double,double,uint64_t,int);
void bs_destroy(void*);
int bs_search(void*,const BSInput*,int,double,double,double*);
int bs_iterative(void*,int,double,int,BSResult*);
int bs_matrix(void*,int,double*);
int bs_stats(void*,BSResult*);
#ifdef __cplusplus
}
#endif
#endif
