package org.tekfive.polyglot

/**
 * Requests a serving tier without changing the model or reasoning effort.
 * Availability depends on the endpoint, model, region, and account. Providers may serve a
 * lower tier under load; this is not a latency guarantee. FAST and ULTRAFAST may cost more.
 */
enum class InferenceSpeed {
    STANDARD,
    FAST,
    ULTRAFAST,
}

/** Shared by the router and adapters so direct calls receive the same validation. */
fun ChatRequest.validateInferenceSpeed(provider: ModelProvider) {
    val speed = options.inferenceSpeed ?: return
    require(providerOptions.keys.none { it in INFERENCE_SPEED_BODY_FIELDS }) {
        "Typed inference speed cannot be combined with raw provider serving controls"
    }
    val capability = when (speed) {
        InferenceSpeed.STANDARD -> Capability.INFERENCE_SPEED_STANDARD
        InferenceSpeed.FAST -> Capability.INFERENCE_SPEED_FAST
        InferenceSpeed.ULTRAFAST -> Capability.INFERENCE_SPEED_ULTRAFAST
    }
    if (capability !in provider.capabilities) {
        throw UnsupportedCapabilityException(provider.id, capability, "Provider ${provider.id} does not support inference speed $speed")
    }
}

private val INFERENCE_SPEED_BODY_FIELDS = setOf(
    "speed", "service_tier", "serviceTier", "performanceConfig", "performance_config",
    "performanceConfigLatency", "performance_config_latency",
)
