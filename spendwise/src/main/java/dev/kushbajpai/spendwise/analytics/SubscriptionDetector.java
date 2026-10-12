package dev.kushbajpai.spendwise.analytics;

import dev.kushbajpai.spendwise.domain.Transaction;
import dev.kushbajpai.spendwise.domain.TransactionType;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.time.LocalDate;
import java.time.temporal.ChronoUnit;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.stream.Collectors;
import org.springframework.stereotype.Component;

/**
 * Finds recurring charges (subscriptions, memberships, EMIs) with plain statistics - no AI.
 *
 * <p>A merchant is recurring when its charges arrive at a regular interval (weekly, monthly
 * or yearly) with a stable amount. We tolerate one irregular gap and price changes up to
 * {@link #AMOUNT_TOLERANCE}, and drop patterns whose next charge is long overdue (probably
 * cancelled).
 */
@Component
public class SubscriptionDetector {

    static final BigDecimal AMOUNT_TOLERANCE = new BigDecimal("0.25");
    private static final double MIN_REGULAR_SHARE = 0.75;

    public List<Subscription> detect(List<Transaction> transactions, LocalDate today) {
        Map<String, List<Transaction>> byMerchant = transactions.stream()
                .filter(t -> t.getType() == TransactionType.DEBIT)
                .collect(Collectors.groupingBy(t -> t.getMerchantKey() + "|" + t.getCurrency()));

        List<Subscription> found = new ArrayList<>();
        for (List<Transaction> group : byMerchant.values()) {
            group.sort(Comparator.comparing(Transaction::getDate));
            analyse(group, today).ifPresent(found::add);
        }
        found.sort(Comparator.comparing(Subscription::monthlyCost).reversed());
        return found;
    }

    Optional<Subscription> analyse(List<Transaction> charges, LocalDate today) {
        if (charges.size() < 2) return Optional.empty();

        List<Long> gaps = new ArrayList<>();
        for (int i = 1; i < charges.size(); i++) {
            gaps.add(ChronoUnit.DAYS.between(charges.get(i - 1).getDate(), charges.get(i).getDate()));
        }
        long medianGap = median(gaps);

        for (Frequency f : Frequency.values()) {
            if (!f.matches(medianGap) || charges.size() < f.minOccurrences) continue;

            long regular = gaps.stream().filter(f::matches).count();
            if ((double) regular / gaps.size() < MIN_REGULAR_SHARE) return Optional.empty();
            if (!stableAmounts(charges)) return Optional.empty();

            Transaction last = charges.get(charges.size() - 1);
            LocalDate next = last.getDate().plusDays(medianGap);
            // Overdue by more than a full cycle: most likely cancelled already.
            if (today.isAfter(next.plusDays(f.typicalDays()))) return Optional.empty();

            BigDecimal previous = charges.get(charges.size() - 2).getAmount();
            return Optional.of(new Subscription(
                    last.getMerchantKey(),
                    f,
                    last.getAmount(),
                    last.getCurrency(),
                    charges.size(),
                    last.getDate(),
                    next,
                    f.monthlyCost(last.getAmount()),
                    last.getAmount().compareTo(previous) > 0));
        }
        return Optional.empty();
    }

    private static boolean stableAmounts(List<Transaction> charges) {
        List<BigDecimal> amounts = charges.stream().map(Transaction::getAmount).sorted().toList();
        BigDecimal median = amounts.get(amounts.size() / 2);
        if (median.signum() == 0) return false;
        return amounts.stream().allMatch(a -> a.subtract(median).abs()
                        .divide(median, 4, RoundingMode.HALF_UP)
                        .compareTo(AMOUNT_TOLERANCE) <= 0);
    }

    private static long median(List<Long> values) {
        List<Long> sorted = values.stream().sorted().toList();
        return sorted.get(sorted.size() / 2);
    }
}
