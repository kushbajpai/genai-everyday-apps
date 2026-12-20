package dev.kushbajpai.spendwise.analytics;

import java.math.BigDecimal;
import java.time.LocalDate;

public record Subscription(
        String merchant,
        Frequency frequency,
        BigDecimal currentAmount,
        String currency,
        int occurrences,
        LocalDate lastCharged,
        LocalDate nextExpected,
        BigDecimal monthlyCost,
        /** The latest charge is higher than the one before: a silent price rise. */
        boolean priceIncreased) {}
