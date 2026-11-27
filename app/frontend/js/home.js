async function setHomeActions() {
  const availability = document.getElementById("research-availability");
  try {
    const response = await fetch("/api/workspace/onboarding", {
      signal: AbortSignal.timeout(5000),
    });
    if (!response.ok) throw new Error("Unable to check availability.");
    const options = await response.json();
    if (options.workspaces_only) {
      availability.textContent = "Research Console is unavailable on this deployment.";
    } else {
      document.getElementById("open-research").hidden = false;
      document.getElementById("nav-research").hidden = false;
      availability.hidden = true;
    }
    if (options.signup_enabled) {
      document.getElementById("create-workspace-link").hidden = false;
      document.getElementById("open-workspace-link").textContent = "Sign in";
    }
  } catch {
    availability.textContent = "Couldn’t check Research Console availability. Refresh to try again.";
  }
}

setHomeActions();
