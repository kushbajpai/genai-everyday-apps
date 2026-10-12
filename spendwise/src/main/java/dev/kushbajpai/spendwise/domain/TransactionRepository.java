package dev.kushbajpai.spendwise.domain;

import java.time.LocalDate;
import java.util.Collection;
import java.util.List;
import java.util.Set;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;

public interface TransactionRepository extends JpaRepository<Transaction, Long> {

    List<Transaction> findByDateBetweenOrderByDateDescIdDesc(LocalDate from, LocalDate to);

    List<Transaction> findByTypeAndDateAfterOrderByDate(TransactionType type, LocalDate after);

    @Query("select t.fingerprint from Transaction t where t.fingerprint in :fingerprints")
    Set<String> findExistingFingerprints(Collection<String> fingerprints);
}
