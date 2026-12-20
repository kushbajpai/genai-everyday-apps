package dev.kushbajpai.spendwise.ai;

import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.boot.context.properties.bind.DefaultValue;

/**
 * @param model Claude model ID
 * @param effort low | medium | high - trades reasoning depth for latency and cost
 * @param fallbacks retry server-side on another model if a safety classifier declines
 */
@ConfigurationProperties("spendwise.ai")
public record AiProperties(
        @DefaultValue("claude-opus-5-5") String model,
        @DefaultValue("medium") String effort,
        @DefaultValue("true") boolean fallbacks) {}
