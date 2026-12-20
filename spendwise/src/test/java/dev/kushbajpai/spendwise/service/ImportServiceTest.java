package dev.kushbajpai.spendwise.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import dev.kushbajpai.spendwise.ai.ExtractedTransaction;
import dev.kushbajpai.spendwise.domain.Category;
import dev.kushbajpai.spendwise.domain.Transaction;
import dev.kushbajpai.spendwise.domain.TransactionType;
import java.time.LocalDate;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

class ImportServiceTest {

    private static final LocalDate TODAY = LocalDate.parse("2026-10-12");

    @Test
    void normalisesValidModelOutput() {
        Transaction t = ImportService.toEntity(
                new ExtractedTransaction("2026-10-10", " UPI/Swiggy ", -249.505, "inr", Category.DINING,
                        TransactionType.DEBIT),
                TODAY);
        assertThat(t.getAmount()).isEqualByComparingTo("249.51");
        assertThat(t.getCurrency()).isEqualTo("INR");
        assertThat(t.getMerchantKey()).isEqualTo("SWIGGY");
        assertThat(t.getFingerprint()).hasSize(64);
    }

    @Test
    void creditsWithoutCategoryBecomeIncome() {
        Transaction t = ImportService.toEntity(
                new ExtractedTransaction("2026-10-01", "Acme Corp", 5000, "USD", null, TransactionType.CREDIT),
                TODAY);
        assertThat(t.getCategory()).isEqualTo(Category.INCOME);
    }

    @ParameterizedTest
    @CsvSource({
        "10/10/2026, Shop, 10,   USD",  // non-ISO date
        "2027-01-01, Shop, 10,   USD",  // future
        "2026-10-10, '',   10,   USD",  // no merchant
        "2026-10-10, Shop, 0,    USD",  // zero
        "2026-10-10, Shop, 10,   $",    // bad currency
    })
    void rejectsInvalidModelOutput(String date, String merchant, double amount, String currency) {
        var e = new ExtractedTransaction(date, merchant, amount, currency, Category.OTHER, TransactionType.DEBIT);
        assertThatThrownBy(() -> ImportService.toEntity(e, TODAY)).isInstanceOf(IllegalArgumentException.class);
    }
}
