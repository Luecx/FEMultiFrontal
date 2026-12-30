#ifndef FEMF_CCOLAMD_CONFIG_H
#define FEMF_CCOLAMD_CONFIG_H
/* Standalone 64-bit configuration. Prefix compiled symbols so an
 * application may also link its own SuiteSparse without collisions. */
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#define SuiteSparse_long int64_t
#define SuiteSparse_long_max INT64_MAX
#define SuiteSparse_long_id "%" PRId64
#define SUITESPARSE_PRINTF(args) printf args
#define ccolamd_l_recommended femf_ccolamd_l_recommended
#define ccolamd_l_set_defaults femf_ccolamd_l_set_defaults
#define ccolamd2_l femf_ccolamd2_l
#define ccolamd_l femf_ccolamd_l
#define ccolamd_l_apply_order femf_ccolamd_l_apply_order
#define ccolamd_l_postorder femf_ccolamd_l_postorder
#define ccolamd_l_post_tree femf_ccolamd_l_post_tree
#define ccolamd_l_fsize femf_ccolamd_l_fsize
#define csymamd_l femf_csymamd_l
#define ccolamd_l_report femf_ccolamd_l_report
#define csymamd_l_report femf_csymamd_l_report
#endif
