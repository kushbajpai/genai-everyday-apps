package dev.kushbajpai.spendwise.ai;

import com.fasterxml.jackson.annotation.JsonPropertyDescription;
import java.util.List;

public record ExtractionResult(
        @JsonPropertyDescription("Every real transaction found. Ignore OTPs, balance-only alerts and ads.")
                List<ExtractedTransaction> transactions) {}
