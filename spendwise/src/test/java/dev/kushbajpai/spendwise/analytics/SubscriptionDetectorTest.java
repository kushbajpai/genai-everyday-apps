package dev.kushbajpai.spendwise.analytics;

import static dev.kushbajpai.spendwise.TestData.debit;
import static dev.kushbajpai.spendwise.TestData.tx;
import static org.assertj.core.api.Assertions.assertThat;

import dev.kushbajpai.spendwise.domain.Category;
import dev.kushbajpai.spendwise.domain.Transaction;
import dev.kushbajpai.spendwise.domain.TransactionType;
import java.math.BigDecimal;
import java.time.LocalDate;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class SubscriptionDetectorTest {

    private final SubscriptionDetector detector = new SubscriptionDetector();
    private static final LocalDate TODAY = LocalDate.parse("2026-10-12");

    @Test
    void detectsMonthlySubscriptionWithPriceIncreaseAndNextDate() {
        List<Transaction> txs = new ArrayList<>(List.of(
                debit("2026-06-03", "NETFLIX.COM*1", "15.49", Category.SUBSCRIPTIONS),
                debit("2026-07-03", "Netflix Inc.", "15.49", Category.SUBSCRIPTIONS),
                debit("2026-08-02", "NETFLIX.COM*2", "15.49", Category.SUBSCRIPTIONS),
                debit("2026-09-03", "NETFLIX.COM*3", "17.99", Category.SUBSCRIPTIONS),
                // Noise: groceries at irregular intervals and amounts.
                debit("2026-09-01", "Whole Foods", "82.10", Category.GROCERIES),
                debit("2026-09-09", "Whole Foods", "12.40", Category.GROCERIES),
                debit("2026-09-28", "Whole Foods", "140.00", Category.GROCERIES)));

        List<Subscription> subs = detector.detect(txs, TODAY);

        assertThat(subs).singleElement().satisfies(s -> {
            assertThat(s.merchant()).isEqualTo("NETFLIX");
            assertThat(s.frequency()).isEqualTo(Frequency.MONTHLY);
            assertThat(s.occurrences()).isEqualTo(4);
            assertThat(s.priceIncreased()).isTrue();
            assertThat(s.currentAmount()).isEqualByComparingTo("17.99");
            assertThat(s.nextExpected()).isEqualTo(LocalDate.parse("2026-10-03"));
        });
    }

    @Test
    void weeklyAndYearlyAreConvertedToMonthlyCost() {
        List<Transaction> txs = new ArrayList<>(List.of(
                debit("2026-09-14", "Gym Pass", "10.00", Category.HEALTH),
                debit("2026-09-21", "Gym Pass", "10.00", Category.HEALTH),
                debit("2026-09-28", "Gym Pass", "10.00", Category.HEALTH),
                debit("2026-10-05", "Gym Pass", "10.00", Category.HEALTH),
                debit("2024-11-01", "Amazon Prime", "139.00", Category.SUBSCRIPTIONS),
                debit("2025-11-01", "Amazon Prime", "139.00", Category.SUBSCRIPTIONS)));

        List<Subscription> subs = detector.detect(txs, TODAY);

        assertThat(subs).extracting(Subscription::merchant, Subscription::frequency, Subscription::monthlyCost)
                .containsExactly(
                        org.assertj.core.groups.Tuple.tuple("GYM PASS", Frequency.WEEKLY, new BigDecimal("43.33")),
                        org.assertj.core.groups.Tuple.tuple("AMAZON PRIME", Frequency.YEARLY, new BigDecimal("11.58")));
    }

    @Test
    void ignoresCancelledIrregularOrVaryingCharges() {
        List<Transaction> txs = new ArrayList<>(List.of(
                // Stopped in May: overdue by far more than a cycle.
                debit("2026-03-01", "Spotify", "9.99", Category.SUBSCRIPTIONS),
                debit("2026-04-01", "Spotify", "9.99", Category.SUBSCRIPTIONS),
                debit("2026-05-01", "Spotify", "9.99", Category.SUBSCRIPTIONS),
                // Monthly timing but wildly different amounts: a shop, not a subscription.
                debit("2026-07-10", "Corner Store", "5.00", Category.SHOPPING),
                debit("2026-08-10", "Corner Store", "60.00", Category.SHOPPING),
                debit("2026-09-10", "Corner Store", "22.00", Category.SHOPPING),
                // Only two monthly charges: not enough evidence yet.
                debit("2026-08-20", "New App", "4.99", Category.SUBSCRIPTIONS),
                debit("2026-09-20", "New App", "4.99", Category.SUBSCRIPTIONS),
                // Credits (salary) are never subscriptions.
                tx("2026-08-01", "Employer", "3000", Category.INCOME, TransactionType.CREDIT, "USD"),
                tx("2026-09-01", "Employer", "3000", Category.INCOME, TransactionType.CREDIT, "USD"),
                tx("2026-10-01", "Employer", "3000", Category.INCOME, TransactionType.CREDIT, "USD")));

        assertThat(detector.detect(txs, TODAY)).isEmpty();
    }
}
