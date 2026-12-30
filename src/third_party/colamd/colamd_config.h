#ifndef FEMF_COLAMD_CONFIG_H
#define FEMF_COLAMD_CONFIG_H

/* Standalone configuration for the vendored COLAMD 2.9.6 source.
 * Use 64-bit workspace indices and private, prefixed ABI symbols so that
 * applications may link their own SuiteSparse without symbol interposition. */
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#define SuiteSparse_long int64_t
#define SuiteSparse_long_max INT64_MAX
#define SuiteSparse_long_id "%" PRId64
#define SUITESPARSE_PRINTF(args) printf args
#define colamd_l_recommended femf_colamd_l_recommended
#define colamd_l_set_defaults femf_colamd_l_set_defaults
#define colamd_l femf_colamd_l
#define colamd_l_report femf_colamd_l_report
#define symamd_l femf_symamd_l
#define symamd_l_report femf_symamd_l_report

#endif
