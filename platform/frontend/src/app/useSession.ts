import { useEffect, useState } from "react";
import { clearSession, currentUser, onUnauthorized } from "../api/client";
import type { User } from "../api/client";

/**
 * Owns the stored session and keeps it aligned with the API.
 *
 * A stored user record outlives an expired token, so the session is confirmed
 * against the API before any page renders.
 */
export function useSession() {
  const [user, setUser] = useState<User | null>(() => {
    const raw = localStorage.getItem("gearsense_user");
    return raw ? JSON.parse(raw) : null;
  });
  const [checkingSession, setCheckingSession] = useState(() =>
    Boolean(localStorage.getItem("gearsense_token")),
  );

  useEffect(() => {
    let cancelled = false;
    if (!localStorage.getItem("gearsense_token")) {
      setCheckingSession(false);
      return;
    }
    currentUser()
      .then((me) => {
        if (cancelled) return;
        localStorage.setItem("gearsense_user", JSON.stringify(me));
        setUser(me);
      })
      .catch(() => {
        if (cancelled) return;
        clearSession();
        setUser(null);
      })
      .finally(() => {
        if (!cancelled) setCheckingSession(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    onUnauthorized(() => setUser(null));
    return () => onUnauthorized(null);
  }, []);

  /** Clear the local session without navigating; the caller owns routing. */
  function endSession() {
    clearSession();
    setUser(null);
  }

  return { user, setUser, checkingSession, endSession };
}
