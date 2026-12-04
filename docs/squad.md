# Bring your squad

A public team ID or Points page URL is enough for a lineup when the official site is reachable. You can also attach a screenshot or list of your 15 players to your coding agent. Resolve the players by official ID or exact name, club and position, using the ID for any unresolved duplicate. Your agent provider handles attachments according to its own settings. FPL Assistant's CLI reads the resulting JSON locally. [Offline squad lineup](../README.md#offline-squad-lineup)

For direct file input, use the shape below. These IDs belong to the synthetic demo. For your own team use current official player IDs, season and target gameweek. Running the file with `--demo --squad` tests the format offline.

```json
{
  "season": "2026/27",
  "gameweek": 8,
  "player_ids": [1, 5, 6, 7, 15, 16, 17, 18, 25, 26, 27, 2, 8, 9, 19]
}
```

The tool selects the formation and bench order. IDs must identify 2 goalkeepers, 5 defenders, 5 midfielders and 3 forwards. For transfers add the current facts below. Keep money in integer tenths of a million, so £1.5m is `15`.

| Optional field | Meaning |
| --- | --- |
| `bank_units` | Current bank after transfers already made |
| `free_transfers_at_event_start` | Inventory before this gameweek's moves |
| `transfers_made_this_event` | Number already executed |
| `confirmed_hit_points` | Positive cost already committed |
| `current_chip` | Confirmed active chip, or the string `"none"` |
| `selling_prices` | Object keyed by owned player ID. Each entry holds the observed market price and your confirmed personal sale price |

With incomplete finances the report gives a lineup and lists the missing facts. Wildcard and Free Hit uploads receive lineup analysis for the supplied squad. Run again with a reconciled persistent squad for future decisions. Keep personal files in ignored `data/`.


## Save once and return

Use your team ID to generate the whole file. Substitute your own ID and use a new filename for each gameweek.

```sh
uv run --no-dev --locked --project backend fpl-assistant --team 123456 --save-squad data/my-team.json --json
uv run --no-dev --locked --project backend fpl-assistant --squad data/my-team.json --json
```

The first command fills the player IDs and market prices. Its report includes any bank, hits, transfers and chip recorded at the previous deadline for reference. Current finances stay unknown until you supply them. Check that the draft reflects any moves since that deadline, especially after a Free Hit. The second command refreshes the current catalogue and scores the saved squad.

For example, an owned player with ID 42, market price £7.8m and personal selling price £7.5m would have this entry inside `selling_prices`.

```json
"42": {"market_price_units": 78, "selling_price_units": 75}
```

Use `null` for an unknown selling price. If the market changes, use `--catalogue` to refresh the affected player's market value and reconfirm their selling price on your FPL Transfers page. Older files with bare numeric sale prices also need that confirmation. Public-history estimates are available with `--team … --estimate-prices`. They appear separately in the report and leave your draft's confirmed prices untouched.

Try the entire workflow offline after installation with a new synthetic file.

```sh
uv run --no-dev --locked --project backend fpl-assistant --demo --save-squad data/demo-gw8.json
uv run --no-dev --locked --project backend fpl-assistant --demo --squad data/demo-gw8.json
```

To practice what confirmation changes, open that synthetic file, note its `bank_units`, then set it to `null`. Run the second command again. You will get the lineup and a request for the current bank. Restore the original value and rerun to see the transfer comparison. A real import starts with every unconfirmed financial field set to `null`. Keep the 15 imported IDs unless your actual ownership has changed.

New public imports include the source gameweek and an ownership_confirmed field. Review all 15 players, correct any moves since that deadline, and set ownership_confirmed to true in the draft. After Free Hit, enter the permanent squad. Financial inputs and all current selling prices need their own confirmations. Version 2 reports return null for net totals when transfer analysis is unavailable and supply named lineup roles and missing selling prices.
