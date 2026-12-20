package dev.kushbajpai.spendwise.analytics;

import java.math.BigDecimal;
import java.math.RoundingMode;

public enum Frequency {
    WEEKLY(5, 9, 3, "4.3333"),
    MONTHLY(26, 35, 3, "1"),
    YEARLY(350, 380, 2, "0.0833");

    final int minDays;
    final int maxDays;
    /** Charges needed before we call it a pattern rather than coincidence. */
    final int minOccurrences;
    private final BigDecimal perMonth;

    Frequency(int minDays, int maxDays, int minOccurrences, String perMonth) {
        this.minDays = minDays;
        this.maxDays = maxDays;
        this.minOccurrences = minOccurrences;
        this.perMonth = new BigDecimal(perMonth);
    }

    boolean matches(long days) {
        return days >= minDays && days <= maxDays;
    }

    int typicalDays() {
        return (minDays + maxDays) / 2;
    }

    BigDecimal monthlyCost(BigDecimal amount) {
        return amount.multiply(perMonth).setScale(2, RoundingMode.HALF_UP);
    }
}
