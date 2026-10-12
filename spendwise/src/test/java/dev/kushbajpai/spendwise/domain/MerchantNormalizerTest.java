package dev.kushbajpai.spendwise.domain;

import static org.assertj.core.api.Assertions.assertThat;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

class MerchantNormalizerTest {

    @ParameterizedTest
    @CsvSource({
        "NETFLIX.COM*8273,         NETFLIX",
        "Netflix Inc.,             NETFLIX",
        "POS NETFLIX 4412,         NETFLIX",
        "UPI/Swiggy Pvt Ltd,       SWIGGY",
        "SQ *BLUE BOTTLE COFFEE,   BLUE BOTTLE COFFEE",
        "APPLE.COM/BILL,           UNKNOWN",
        "'   ',                    UNKNOWN",
    })
    void normalisesCommonBankSpellings(String raw, String expected) {
        assertThat(MerchantNormalizer.key(raw)).isEqualTo(expected);
    }
}
