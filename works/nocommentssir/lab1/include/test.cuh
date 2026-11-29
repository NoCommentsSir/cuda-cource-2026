#ifndef TEST_H
#define TEST_H

#include <string>

struct ComparisonResult {
    bool passed;
    float error;
    int error_count;
    std::string message;
};

void vecAdd_cpu(float *a, float *b, float *c, int n);
void SAXPY_cpu(float *a, float *b, float *c, int n, float k);
void ReLU_cpu(float *a, float *c, int n);

ComparisonResult compare_vectors(float *computed, float *reference, int n, float tol = 1e-5f);

float *generate_test_data(int n, int seed = 42);
float *generate_mixed_signs(int n);

#endif // TEST_H