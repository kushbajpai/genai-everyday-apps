package dev.kushbajpai.spendwise.ai;

import java.time.LocalDate;
import java.util.List;

/** Port for turning unstructured financial text or images into transactions. */
public interface TransactionExtractor {

    List<ExtractedTransaction> fromText(String text, LocalDate today);

    List<ExtractedTransaction> fromImage(byte[] image, String mediaType, LocalDate today);
}
