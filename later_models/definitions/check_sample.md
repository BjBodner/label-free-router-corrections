# Manual check: seeded 10% sample of the LLM-drafted definitions

For each one, tick it if the definition is correct and unambiguous, or write the fix. Fixes go into the
JSON by hand BEFORE the definitions are hashed into docs/preregistration.md.

## banking77 (8 of 77)

- [ ] **beneficiary not allowed**
  - short: User cannot add or send money to a recipient because the beneficiary is rejected.
  - long: Covers problems where the system refuses a payee or beneficiary for a transfer. Not for transfers that fail or are declined after the beneficiary is accepted, nor for cancelling a transfer.
- [ ] **card about to expire**
  - short: User asks about a card nearing expiry, including renewal or replacement.
  - long: Covers questions on what to do when a card is close to its expiry date, how to renew it or get a replacement. Not for first-time card orders, spare cards, or lost or compromised cards.
- [ ] **card payment wrong exchange rate**
  - short: User believes a card payment used an incorrect exchange rate.
  - long: Covers complaints that a foreign-currency card payment was converted at a wrong or unexpected rate. Not for general exchange rate questions or exchange fees in the app.
- [ ] **card swallowed**
  - short: User's card was retained or swallowed by an ATM.
  - long: Covers situations where an ATM kept or swallowed the card. Not for declined withdrawals, a lost or stolen card, or a card that simply does not work.
- [ ] **cash withdrawal not recognised**
  - short: User does not recognise a cash withdrawal on their account.
  - long: Covers disputes about ATM withdrawals the user did not make or cannot identify. Not for withdrawal fees, declined withdrawals, or unrecognised card payments.
- [ ] **contactless not working**
  - short: User's contactless payments are not working on their card.
  - long: Covers cases where tap-to-pay fails while the card may otherwise work. Not for general card failures, declined payments, or mobile wallet issues.
- [ ] **direct debit payment not recognised**
  - short: User does not recognise a direct debit payment on their account.
  - long: Covers disputes about direct debit payments the user did not authorize or cannot identify. Not for unrecognised card payments or cash withdrawals.
- [ ] **edit personal details**
  - short: User wants to change personal details held on their account.
  - long: Covers updating details such as name, address, phone number or email. Not for identity verification problems or age requirements.

## clinc150 (15 of 150)

- [ ] **book flight**
  - short: Requests to search for and book airline flights.
  - long: Covers reserving plane tickets for a trip. Not for checking the status of an existing flight, carry-on rules, or car rentals.
- [ ] **change user name**
  - short: User wants to change the name the assistant uses for them or their account name.
  - long: Covers requests to update or rename the user's username or the name by which the assistant addresses them. Not for changing assistant settings like volume or syncing devices.
- [ ] **direct deposit**
  - short: Asks about setting up or checking direct deposit of pay.
  - long: Requests regarding direct deposit details, such as enrolling, updating accounts, or confirming deposits. Not about income amounts, taxes, or paying bills.
- [ ] **flight status**
  - short: Requests for the status of an existing flight, such as delays or arrival.
  - long: Covers checking whether a flight is on time, delayed, or its gate and arrival information. Not for booking flights or baggage rules.
- [ ] **food last**
  - short: Questions about how long food stays fresh or safe to eat.
  - long: Covers shelf life and storage duration of food items, leftovers, or groceries. Not for card or document expiration, or meal ideas.
- [ ] **insurance change**
  - short: Requests to change or update an insurance policy or its details.
  - long: Covers modifying coverage, beneficiaries, or policy information. Not for general insurance questions (insurance) or fraud reports.
- [ ] **lost luggage**
  - short: Reports or asks about luggage lost during travel.
  - long: Statements or requests about missing, delayed, or misplaced baggage on a trip. Not about order tracking or finding a lost phone.
- [ ] **nutrition info**
  - short: Asking for calorie or nutrient content of a food or dish.
  - long: Covers requests for calories, macros, vitamins, or other nutritional values of foods, ingredients, or meals. Not for restaurant reviews, unit conversions of ingredient amounts (measurement conversion), or cooking instructions.
- [ ] **order status**
  - short: Asks where an order is or when a purchased item will arrive.
  - long: Requests to track or check the progress, shipping, or delivery of a purchase or online order. Not about application status, PTO request status, or reservation confirmation.
- [ ] **payday**
  - short: Questions about when the user's next paycheck arrives.
  - long: Covers asking about pay dates or salary deposit timing. Not for bills due, transactions, or spending.
- [ ] **restaurant reservation**
  - short: Asking to book a table at a restaurant.
  - long: Covers requests to make a reservation with a restaurant for a given date, time, and party size. Not for asking whether a place accepts reservations (accept reservations) or for reviews (restaurant reviews).
- [ ] **sync device**
  - short: User wants to connect, pair, or synchronize a device with the assistant or account.
  - long: Covers requests to link, pair, or sync phones, speakers, or other devices so they work together. Not for changing volume, updating playlists, or changing account settings.
- [ ] **user name**
  - short: Asking what the assistant knows as the user's name.
  - long: Covers questions asking the assistant to state the user's own name, or what name it has on record for them. Not for asking the assistant's name or for changing settings like language.
- [ ] **what are your hobbies**
  - short: Asking the assistant about its own hobbies or interests.
  - long: Covers small talk questions about what the assistant likes to do or its pastimes. Not for questions about pets (do you have pets), the meaning of life, or requests for jokes.
- [ ] **what can i ask you**
  - short: Asks what the assistant can do or which questions it can handle.
  - long: Requests for the assistant's capabilities, features, or example topics. Not about who made it, its age, or whether it is a bot.

## hwu64 (6 of 64)

- [ ] **calendar query**
  - short: Asks about events, appointments, or meetings on the calendar.
  - long: Requests to look up what is scheduled on the calendar for a date or period, or when a particular event occurs. It does not cover adding events (calendar set), deleting them (calendar remove), or asking about the current date or time (datetime query).
- [ ] **iot hue lightup**
  - short: Asks to brighten or increase the brightness of smart lights.
  - long: Requests to make smart lights brighter, by an amount or to a higher level. It does not cover turning lights on from off (iot hue lighton), dimming (iot hue lightdim), or raising audio volume (audio volume up).
- [ ] **lists remove**
  - short: Asks to delete a list or remove items from a list.
  - long: Requests to clear a list or take specific entries off it. It does not cover creating lists or adding items (lists createoradd) or reading them (lists query), and is separate from removing calendar events.
- [ ] **music query**
  - short: Asks for information about the currently playing or a specific song or artist.
  - long: Requests to identify a song, artist, or album, such as what is playing now or who sings a track. It does not cover expressing taste or similarity (music likeness) or commands to start, stop, or adjust playback.
- [ ] **transport query**
  - short: Ask about public transport routes, schedules, or directions and travel options.
  - long: Requests for how to get somewhere, transit times, routes, or schedules for buses, trains, and similar services. Not for booking a taxi or buying tickets, nor for road traffic conditions.
- [ ] **transport ticket**
  - short: Request to buy or book a travel ticket.
  - long: Requests to purchase or reserve tickets for trains, buses, flights, or other transport. Not for checking schedules or routes, which is transport query, nor for taxis.

## massive_en (6 of 60)

- [ ] **alarm remove**
  - short: Asks to cancel, delete or turn off an existing alarm.
  - long: Covers requests to remove or disable one or all previously set alarms. It should not be confused with setting a new alarm (alarm set) or merely checking alarms (alarm query).
- [ ] **iot hue lightchange**
  - short: Asks to change the color or scene of smart lights.
  - long: Covers requests to set smart bulbs to a specific color or tone. It differs from switching lights on or off (iot hue lighton, lightoff) or changing brightness (lightdim, lightup).
- [ ] **iot wemo off**
  - short: Asks to turn off a smart plug or switch device.
  - long: Covers requests to power off a connected plug or socket-controlled appliance. It differs from turning off lights (iot hue lightoff) and from turning plugs on (iot wemo on).
- [ ] **music query**
  - short: Asks for information about music, such as the current song, artist or album.
  - long: Covers questions about what is playing, who performs it, or other music facts. It does not cover playback settings (music settings), expressing preferences (music likeness, dislikeness), or general knowledge questions.
- [ ] **qa maths**
  - short: Requests to calculate, solve or convert a mathematical expression or quantity.
  - long: Covers arithmetic, percentages, equations and unit conversions asked as calculations. Not for currency conversion, stock prices, or general factual questions that merely contain numbers.
- [ ] **transport query**
  - short: Questions about public transport routes, schedules or how to travel somewhere.
  - long: Covers asking about train, bus or other transit times, connections, and directions or journey options. Not for booking tickets, ordering taxis, or road traffic conditions.
