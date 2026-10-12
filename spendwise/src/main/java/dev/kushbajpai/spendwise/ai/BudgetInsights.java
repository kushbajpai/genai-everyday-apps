package dev.kushbajpai.spendwise.ai;

import com.fasterxml.jackson.annotation.JsonPropertyDescription;
import java.util.List;

public record BudgetInsights(
        @JsonPropertyDescription("One friendly sentence summarising the month.") String headline,
        @JsonPropertyDescription("2-4 specific, actionable tips ordered by impact.") List<Tip> tips) {

    public record Tip(
            String title,
            @JsonPropertyDescription("Two sentences max, referencing the user's actual numbers.") String detail,
            @JsonPropertyDescription("Realistic monthly saving in the user's main currency, 0 if unknown.")
                    double estimatedMonthlySaving) {}
}
