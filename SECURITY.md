# Security

Dollar Detective is a free, open-source desktop app run by one collector. It's built with
heavy help from an AI coding assistant, so we try to make every claim checkable.

**What it connects to, what it changes on your computer, how the pattern sandbox works and
what isn't fixed yet, each with a way to verify it:**
**https://dollardetective.online/verify.html**

## Reporting a problem

Please report security problems **privately** through GitHub:
[Report a vulnerability](https://github.com/ptbarros/dollar-bill-processor/security/advisories/new)
(the repository's Security tab → "Report a vulnerability"). Please don't open a public issue
for something that could hurt users before it's fixed.

Especially welcome:

- a pattern (`.lua`), `.ddpat` bundle or backup file that can reach Python, the file system
  or the OS, or write outside the app's folders;
- any network connection the verify page doesn't list;
- anything in the installer or updater the verify page doesn't mention.

This is a hobby project with no bug bounty. You'll get a reply, credit in the release notes
if you'd like it, and a fix in the next release for anything real.

## Supported versions

Only the latest release gets fixes. The in-app updater (or the
[Releases page](https://github.com/ptbarros/dollar-bill-processor/releases)) gets you there.
