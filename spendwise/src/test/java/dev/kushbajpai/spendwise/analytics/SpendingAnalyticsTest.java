package dev.kushbajpai.spendwise.analytics;

import static dev.kushbajpai.spendwise.TestData.debit;
import static dev.kushbajpai.spendwise.TestData.tx;
import static org.assertj.core.api.Assertions.assertThat;

import dev.kushbajpai.spendwise.domain.Category;
import dev.kushbajpai.spendwise.domain.TransactionType;
import java.time.YearMonth;
import java.util.List;
import org.junit.jupiter.api.Test;

class SpendingAnalyticsTest {

    private final SpendingAnalytics analytics = new SpendingAnalytics();

    @Test
    void summarisesByCategoryWithMonthOverMonthChange() {
        var current = List.of(
                debit("2026-10-02", "Swiggy", "30.00", Category.DINING),
                debit("2026-10-05", "Swiggy", "25.00", Category.DINING),
                debit("2026-10-06", "Metro", "45.00", Category.TRANSPORT),
                tx("2026-10-01", "Employer", "1000", Category.INCOME, TransactionType.CREDIT, "USD"),
                // Minority currency is excluded from totals rather than mixed in.
                tx("2026-10-03", "Cafe Paris", "8.00", Category.DINING, TransactionType.DEBIT, "EUR"));
        var previous = List.of(debit("2026-09-10", "Swiggy", "80.00", Category.DINING));

        MonthlySummary s = analytics.summarize(YearMonth.of(2026, 10), current, previous);

        assertThat(s.currency()).isEqualTo("USD");
        assertThat(s.totalSpent()).isEqualByComparingTo("100.00");
        assertThat(s.totalIncome()).isEqualByComparingTo("1000");
        assertThat(s.spendChangePercent()).isEqualTo(25.0);
        assertThat(s.categories()).extracting(MonthlySummary.CategoryTotal::category)
                .containsExactly(Category.DINING, Category.TRANSPORT);
        assertThat(s.categories().get(0).sharePercent()).isEqualTo(55.0);
        assertThat(s.categories().get(0).previousAmount()).isEqualByComparingTo("80.00");
        assertThat(s.topMerchants().get(0).merchant()).isEqualTo("SWIGGY");
        assertThat(s.topMerchants().get(0).count()).isEqualTo(2);
    }

    @Test
    void emptyMonthHasNoChangePercent() {
        MonthlySummary s = analytics.summarize(YearMonth.of(2026, 10), List.of(), List.of());
        assertThat(s.totalSpent()).isEqualByComparingTo("0");
        assertThat(s.spendChangePercent()).isNull();
    }
}
