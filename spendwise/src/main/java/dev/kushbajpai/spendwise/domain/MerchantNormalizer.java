package dev.kushbajpai.spendwise.domain;

import java.util.Locale;
import java.util.Set;
import java.util.regex.Pattern;

/**
 * Collapses the many spellings banks use for one merchant into a stable key, so that
 * "NETFLIX.COM*8273", "Netflix Inc." and "POS NETFLIX 4412" are grouped together.
 */
public final class MerchantNormalizer {

    private static final Pattern PREFIXES =
            Pattern.compile("^(POS|UPI|ACH|NEFT|IMPS|SQ|TST|PAYPAL|GOOGLE|APPLE\\.COM/BILL)\\s*[*:/-]?\\s*");
    private static final Pattern REFERENCE = Pattern.compile("[*#].*$");
    private static final Pattern DOMAIN = Pattern.compile("\\.(COM|NET|IN|CO|IO|ORG)\\b");
    private static final Pattern NON_ALPHA = Pattern.compile("[^A-Z& ]+");
    private static final Set<String> NOISE =
            Set.of("INC", "LLC", "LTD", "PVT", "PRIVATE", "LIMITED", "CORP", "CO", "THE", "PAYMENT", "BILL");

    private MerchantNormalizer() {}

    public static String key(String merchant) {
        if (merchant == null || merchant.isBlank()) {
            return "UNKNOWN";
        }
        String s = merchant.toUpperCase(Locale.ROOT).trim();
        s = PREFIXES.matcher(s).replaceFirst("");
        s = REFERENCE.matcher(s).replaceFirst("");
        s = DOMAIN.matcher(s).replaceAll(" ");
        s = NON_ALPHA.matcher(s).replaceAll(" ");
        StringBuilder out = new StringBuilder();
        for (String word : s.trim().split("\\s+")) {
            if (!word.isEmpty() && !NOISE.contains(word)) {
                if (!out.isEmpty()) out.append(' ');
                out.append(word);
            }
        }
        return out.isEmpty() ? "UNKNOWN" : out.toString();
    }
}
