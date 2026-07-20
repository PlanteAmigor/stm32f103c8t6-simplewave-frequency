/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Copyright (C) 2026 PlanteAmigor */
#ifndef INFERENCE_H
#define INFERENCE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void inference_init(void);
void inference_run(uint16_t* adc_samples, int len, float* out_freq_hz);

#ifdef __cplusplus
}
#endif

#endif
