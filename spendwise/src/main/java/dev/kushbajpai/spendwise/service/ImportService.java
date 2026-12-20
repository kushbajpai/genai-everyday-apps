package dev.kushbajpai.spendwise.service;

import dev.kushbajpai.spendwise.ai.ExtractedTransaction;
import dev.kushbajpai.spendwise.ai.TransactionExtractor;
import dev.kushbajpai.spendwise.domain.Category;
import dev.kushbajpai.spendwise.domain.MerchantNormalizer;
import dev.kushbajpai.spendwise.domain.Transaction;
import dev.kushbajpai.spendwise.domain.TransactionRepository;
import dev.kushbajpai.spendwise.domain.TransactionType;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Clock;
import java.time.LocalDate;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Pattern;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

/**
 * Model output is treated as untrusted input: every field is validated and normalised
 * before it reaches the database, and re-imports are de-duplicated by fingerprint.
 *
 * <p>The (slow) model call happens outside any database transaction; only the
 * de-duplicate-and-save step is transactional.
 */
@Service
public class ImportService {

    public static final int MAX_TEXT_CHARS = 20_000;
    public static final Set<String> IMAGE_TYPES = Set.of("image/jpeg", "image/png", "image/webp", "image/gif");
    private static final Pattern CURRENCY = Pattern.compile("[A-Z]{3}");
    private static final BigDecimal MAX_AMOUNT = new BigDecimal("100000000");

    private final TransactionExtractor extractor;
    private final TransactionRepository repository;
    private final Clock clock;
    private final TransactionTemplate tx;

    public ImportService(
            TransactionExtractor extractor,
            TransactionRepository repository,
            Clock clock,
            PlatformTransactionManager txManager) {
        this.extractor = extractor;
        this.repository = repository;
        this.clock = clock;
        this.tx = new TransactionTemplate(txManager);
    }

    public ImportResult importText(String text) {
        if (text == null || text.isBlank()) throw new IllegalArgumentException("Paste at least one message.");
        if (text.length() > MAX_TEXT_CHARS) {
            throw new IllegalArgumentException("Too much text at once (max " + MAX_TEXT_CHARS + " characters).");
        }
        LocalDate today = LocalDate.now(clock);
        return save(extractor.fromText(text, today), today);
    }

    public ImportResult importReceipt(byte[] image, String mediaType) {
        if (image == null || image.length == 0) throw new IllegalArgumentException("The image is empty.");
        if (mediaType == null || !IMAGE_TYPES.contains(mediaType)) {
            throw new IllegalArgumentException("Upload a JPEG, PNG, WebP or GIF image.");
        }
        LocalDate today = LocalDate.now(clock);
        return save(extractor.fromImage(image, mediaType, today), today);
    }

    ImportResult save(List<ExtractedTransaction> extracted, LocalDate today) {
        List<String> rejected = new ArrayList<>();
        Map<String, Transaction> candidates = new LinkedHashMap<>();
        for (ExtractedTransaction e : extracted) {
            try {
                Transaction t = toEntity(e, today);
                candidates.putIfAbsent(t.getFingerprint(), t);
            } catch (IllegalArgumentException ex) {
                rejected.add(ex.getMessage());
            }
        }
        return tx.execute(status -> {
            Set<String> existing = candidates.isEmpty()
                    ? Set.of()
                    : repository.findExistingFingerprints(candidates.keySet());
            List<Transaction> fresh = candidates.values().stream()
                    .filter(t -> !existing.contains(t.getFingerprint()))
                    .toList();
            int duplicates = extracted.size() - rejected.size() - fresh.size();
            return new ImportResult(repository.saveAll(fresh), duplicates, rejected);
        });
    }

    static Transaction toEntity(ExtractedTransaction e, LocalDate today) {
        String merchant = e.merchant() == null ? "" : e.merchant().strip();
        if (merchant.isEmpty()) throw new IllegalArgumentException("Missing merchant");
        if (merchant.length() > 200) merchant = merchant.substring(0, 200);

        LocalDate date;
        try {
            date = LocalDate.parse(e.date());
        } catch (DateTimeParseException | NullPointerException ex) {
            throw new IllegalArgumentException("Invalid date '" + e.date() + "' for " + merchant);
        }
        if (date.isAfter(today.plusDays(1)) || date.isBefore(today.minusYears(5))) {
            throw new IllegalArgumentException("Implausible date " + date + " for " + merchant);
        }

        if (!Double.isFinite(e.amount())) throw new IllegalArgumentException("Invalid amount for " + merchant);
        BigDecimal amount = BigDecimal.valueOf(Math.abs(e.amount())).setScale(2, RoundingMode.HALF_UP);
        if (amount.signum() == 0 || amount.compareTo(MAX_AMOUNT) > 0) {
            throw new IllegalArgumentException("Implausible amount " + amount + " for " + merchant);
        }

        String currency = e.currency() == null ? "" : e.currency().strip().toUpperCase(Locale.ROOT);
        if (!CURRENCY.matcher(currency).matches()) {
            throw new IllegalArgumentException("Invalid currency '" + e.currency() + "' for " + merchant);
        }
        TransactionType type = e.type() == null ? TransactionType.DEBIT : e.type();
        Category category = e.category() == null ? Category.OTHER : e.category();
        if (type == TransactionType.CREDIT && category == Category.OTHER) category = Category.INCOME;

        String key = MerchantNormalizer.key(merchant);
        return new Transaction(date, merchant, key, amount, currency, category, type,
                fingerprint(date, key, amount, currency, type));
    }

    static String fingerprint(LocalDate date, String key, BigDecimal amount, String currency, TransactionType type) {
        try {
            byte[] hash = MessageDigest.getInstance("SHA-256").digest(
                    String.join("|", date.toString(), key, amount.toPlainString(), currency, type.name())
                            .getBytes(StandardCharsets.UTF_8));
            return HexFormat.of().formatHex(hash);
        } catch (NoSuchAlgorithmException ex) {
            throw new IllegalStateException(ex);
        }
    }
}
