// Test-only readback of the exact configuration CoreML receives.
#import <CoreML/CoreML.h>
#import <CoreML/MLOptimizationHints.h>
#import <objc/runtime.h>
#include <stdio.h>

typedef MLModel *(*LoadModel)(Class, SEL, NSURL *, MLModelConfiguration *,
                              NSError *__autoreleasing *);
static LoadModel original_load;

static MLModel *observe_load(Class receiver, SEL selector, NSURL *url,
                            MLModelConfiguration *configuration,
                            NSError *__autoreleasing *error) {
    if (@available(macOS 15.0, *)) {
        MLOptimizationHints *hints = configuration.optimizationHints;
        const char *strategy = "missing";
        if (hints != nil) {
            switch (hints.specializationStrategy) {
                case MLSpecializationStrategyFastPrediction:
                    strategy = "FastPrediction";
                    break;
                case MLSpecializationStrategyDefault:
                    strategy = "Default";
                    break;
                default:
                    strategy = "unknown";
                    break;
            }
        }
        const char *units = configuration != nil &&
                            configuration.computeUnits == MLComputeUnitsCPUAndNeuralEngine
                                ? "CPUAndNeuralEngine"
                                : "other";
        // The output contains only bounded enum labels. Never print paths,
        // pointers, model bytes, system-specific filenames or error text.
        fprintf(stderr, "probe:effective-specialization %s %s\n", strategy, units);
    }
    return original_load(receiver, selector, url, configuration, error);
}

// Called exactly once from the isolated libtest (one test, one thread), before
// starting the ORT environment. The dylib remains loaded until process exit.
__attribute__((visibility("default")))
int gigastt_coreml_specialization_readback_install(void) {
    if (@available(macOS 15.0, *)) {
        SEL selector = @selector(modelWithContentsOfURL:configuration:error:);
        Method method = class_getClassMethod([MLModel class], selector);
        if (method == NULL || method_getNumberOfArguments(method) != 5
            || original_load != NULL) {
            return 0;
        }
        IMP original = method_getImplementation(method);
        if (original == NULL || original == (IMP)observe_load) {
            return 0;
        }
        original_load = (LoadModel)original;
        return method_setImplementation(method, (IMP)observe_load) == original;
    }
    return 0;
}
