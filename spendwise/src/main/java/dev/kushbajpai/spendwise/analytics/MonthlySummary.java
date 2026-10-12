package dev.kushbajpai.spendwise.analytics;

import dev.kushbajpai.spendwise.domain.Category;
import java.math.BigDecimal;
import java.time.YearMonth;
import java.util.List;

public record MonthlySummary(
        YearMonth month,
        String currency,
        BigDecimal totalSpent,
        BigDecimal totalIncome,
        BigDecimal previousMonthSpent,
        /** Percent change in spending vs. previous month, null when there is no previous data. */
        Double spendChangePercent,
        int transactionCount,
        List<CategoryTotal> categories,
        List<MerchantTotal> topMerchants) {

    public record CategoryTotal(
            Category category, BigDecimal amount, double sharePercent, BigDecimal previousAmount) {}

    public record MerchantTotal(String merchant, BigDecimal amount, int count) {}
}
